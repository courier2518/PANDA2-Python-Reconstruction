"""
analysis.py -- Analysis driver: assembles every constraint margin
==================================================================

This module plays the role of PANDA2's SUBROUTINE STRUCT: for each load
case it runs every applicable buckling / strength check and reports a
PANDA2-style list of MARGINS.  PANDA2 defines margins as (paper Sec. 17,
margin table format, e.g. "crippling margin for stringer segment"):

    MARGIN = (allowable) / (FS * applied) - 1        [ >= 0 is acceptable ]

For eigenvalue (buckling) constraints we follow PANDA2 Eq. (1.1) exactly:

    N_crit = N(Load Set B) + (load factor) * N(Load Set A)

i.e., the buckling load factor lambda scales ONLY the Set-A loads.  With the
SP-8007 recommended linear interaction for combined loads ("the sum of the
various critical load ratios is equal to unity", Sec. 4.1.1.5) the buckling
condition for a mode with critical values {cr_i} is

    sum_i [ (NB_i + lambda * FS * NA_i) / cr_i ] = 1
    =>  lambda = (1 - sum_i NB_i/cr_i) / (FS * sum_i NA_i/cr_i)

and MARGIN = lambda - 1.  (If Set B alone exceeds critical, lambda < 0 and
the margin is reported as failed.)

Checks performed (sources in parentheses):
  1. General instability, smeared stiffeners, combined axial+bending+
     pressure+torsion (SP-8007 Eqs. 52-69 + fixed knockdowns; PANDA2
     'general instability' with both stiffener sets smeared)
  2. Isotropic-unstiffened special case (SP-8007 Eqs. 1-51 incl. the
     gamma(r/t) curves and internal-pressure Delta-gamma)
  3. Panel (inter-ring) instability: smeared-stringer cylinder of length =
     ring spacing (PANDA2: 'panel buckling (between rings with smeared
     stringers)', Sec. 12.1(a))
  4. Wide-column check of the same bay, curvature neglected (PANDA2 Sec. 16)
  5. Local skin buckling in the bay between stiffeners (PANDA2 Sec. 12.1(a),
     closed-form plate model)
  6. Stiffener segment crippling (PANDA2 Sec. 15)
  7. Transverse-shear-deformation knockdown K* applied to buckling loads
     (PANDA2 Eqs. 8.3-8.6)
  8. Material stress margins, max-stress per lamina / von Mises for
     isotropic (PANDA2 constraint set, abstract)
  9. Minimum natural frequency (extension; see vibration.py docstring)

Explicitly OUT of scope (PANDA2 Model Type 2, the discretized BOSOR4-type
panel module): post-local-buckling analysis (Koiter branch), stiffener
rolling with web deformation, stiffener popoff constraints, mode-shape
plots.  These require the finite-difference module discretization and are
documented as future work in the README.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional

import numpy as np

from .materials import Laminate, Lamina
from .smeared import Stiffener, SmearedWall, smear
from . import buckling as bk
from . import knockdown as kd
from .loads import LaunchCondition
from . import vibration as vib


@dataclass
class Margin:
    value: float
    label: str

    @property
    def ok(self) -> bool:
        return self.value >= 0.0


@dataclass
class Structure:
    """The vessel: geometry + skin laminate + optional stiffeners."""
    radius: float
    length: float
    skin: Laminate
    stringers: Optional[Stiffener] = None
    rings: Optional[Stiffener] = None
    boundary: str = "cantilever"          # for beam vibration modes
    nonstructural_mass: float = 0.0       # smeared into vibration mass

    @property
    def is_stiffened(self) -> bool:
        return self.stringers is not None or self.rings is not None

    def bay(self):
        """Skin bay dimensions between stiffeners: (a_axial, b_circ)."""
        a = self.rings.spacing if self.rings else self.length
        b = self.stringers.spacing if self.stringers else math.pi * self.radius
        return a, b

    def weight(self) -> float:
        """Structural mass (density units of the inputs)."""
        w_full = smear(self.skin, self.stringers, self.rings)
        return 2.0 * math.pi * self.radius * self.length * w_full.rho_area


# =============================================================================
# helper: eigenvalue from linear interaction with Load-Set-B offset
# =============================================================================
def _interaction_lambda(ratios_A: List[float], ratios_B: List[float],
                        fs: float) -> float:
    """Solve sum(NB/cr) + lambda*FS*sum(NA/cr) = 1 for lambda.

    ratios_* are individual load/critical ratios (only destabilizing,
    i.e. positive, terms should be passed).  Returns +inf if there is no
    Set-A load (nothing for the eigenvalue to scale).
    """
    sB = sum(ratios_B)
    sA = sum(ratios_A)
    if sA <= 0.0:
        return math.inf if sB < 1.0 else 0.0
    return (1.0 - sB) / (fs * sA)


# =============================================================================
# main entry
# =============================================================================
def analyze(struct: Structure, case: LaunchCondition,
            use_pressure_stabilization: bool = True,
            verbose: bool = True,
            use_module_fd: bool = True) -> List[Margin]:
    """Run all checks for one load case; return the list of margins."""
    margins: List[Margin] = []
    notes: List[str] = []
    r, L = struct.radius, struct.length
    ll = case.line_loads(r)

    # --------------------------------------------------------------- walls
    w_full = smear(struct.skin, struct.stringers, struct.rings)   # everything
    w_str = smear(struct.skin, struct.stringers, None)            # rings off
    A_skin, B_skin, D_skin = struct.skin.abd()
    t = struct.skin.thickness

    # applicability warnings straight from SP-8007 cautions
    if r / t > 1500:
        notes.append("WARNING: r/t > 1500 -- SP-8007 gamma correlation "
                     "unverified in this range (Eq. 10 caution).")
    if L / r > 5:
        notes.append("WARNING: L/r > 5 -- SP-8007 axial-compression "
                     "knockdown unverified; check column buckling & "
                     "shell-column interaction (Sec. 4.1.1.1 caution).")

    # ------------------------------------------------- 1/2. GENERAL BUCKLING
    # Split axial compression into 'uniform' and 'bending-peak' parts so each
    # can take its own knockdown (SP-8007 gives separate gamma for bending).
    NxA_u = max(ll["Nx_axial_only"], 0.0)   # uniform axial (Set A)
    NxA_b = max(ll["Nx_bend"], 0.0)         # bending peak   (Set A)
    NxB = max(ll["NxB"], 0.0)               # fixed axial (pressure relief may
    NxB_relief = min(ll["NxB"], 0.0)        #  make this negative = tension)
    NxyA = abs(ll["NxyA"]); NxyB = abs(ll["NxyB"])
    p_ext = ll["p_ext"]; p_int = ll["p_int"]

    if not struct.is_stiffened and len(struct.skin.plies) == 1 and \
            struct.skin.plies[0].material.E1 == struct.skin.plies[0].material.E2:
        # ---------------- isotropic unstiffened branch (SP-8007 Sec. 4.1.1)
        mat = struct.skin.plies[0].material
        E, nu = mat.E1, mat.nu12
        g_ax = kd.gamma_axial_isotropic(r, t)          # Eq. 9-10
        g_bd = kd.gamma_bending_isotropic(r, t)        # Eq. 14-15
        dgam = (bk.delta_gamma_pressurized(p_int, E, r, t)
                if use_pressure_stabilization else 0.0)  # Fig. 4-5 / Eq. 48

        Nx_cr_c, m, n = bk.iso_axial_Nx_cr(E, nu, t, r, L, min(g_ax + dgam, 1.0))
        Nx_cr_b, _, _ = bk.iso_axial_Nx_cr(E, nu, t, r, L, min(g_bd + dgam, 1.0))
        p_cr, np_ = bk.iso_lateral_pressure_cr(E, nu, t, r, L,
                                               kd.PRESSURE_ISO_GAMMA)  # Eq. 28
        T_cr, tau_cr, regime = bk.iso_torsion_Tcr(E, nu, t, r, L)
        Nxy_cr = tau_cr * t
        crit_label = f"iso closed-form (m={m}, n={n}; torsion: {regime})"
    else:
        # -------- stiffened / orthotropic branch (SP-8007 Sec. 4.1.2)
        Nx_cr_th, m, n = bk.ortho_axial_Nx_cr(w_full, r, L)
        if n <= 4:
            notes.append(f"NOTE: general-instability critical n={n} <= 4; "
                         "SP-8007 warns Donnell theory may err 10-40% vs "
                         "Sanders here (Sec. 4.1.2.1).")
        if struct.is_stiffened:
            g_ax, g_bd = kd.STIFFENED_AXIAL, kd.STIFFENED_BENDING  # 0.65/0.75
        else:  # layered orthotropic, unstiffened: Eqs. 60-63
            g_ax = kd.gamma_axial_orthotropic(r, w_full.Ex, w_full.Ey,
                                              w_full.Dx, w_full.Dy)
            g_bd = kd.gamma_bending_orthotropic(r, w_full.Ex, w_full.Ey,
                                                w_full.Dx, w_full.Dy)
        # Delta-gamma pressurization credit: SP-8007 provides it only for
        # isotropic cylinders (Fig. 4-5).  ASSUMPTION: not extended to the
        # stiffened branch (conservative) -- internal pressure still helps
        # through the axial-tension relief term NxB_relief.
        Nx_cr_c = g_ax * Nx_cr_th
        Nx_cr_b = g_bd * Nx_cr_th
        p_cr_th, mp, np_ = bk.ortho_pressure_cr(w_full, r, L,
                                                hydrostatic=False)
        p_cr = kd.PRESSURE * p_cr_th                       # 0.75, Sec. 4.1.2.3
        T_cr = bk.ortho_torsion_Tcr(w_full, r, L, kd.TORSION)  # 0.67, Eq. 69
        Nxy_cr = T_cr / (2.0 * math.pi * r ** 2)
        crit_label = f"smeared Donnell (m={m}, n={n})"

    # ---- transverse shear deformation knockdown K* (PANDA2 Eqs. 8.3-8.6)
    G_eff = struct.skin.transverse_shear_stiffness()
    Kx = bk.transverse_shear_K(Nx_cr_c, t, G_eff)
    Ky = bk.transverse_shear_K(p_cr * r, t, G_eff)   # hoop resultant at p_cr
    Kxy = bk.transverse_shear_K(Nxy_cr, t, G_eff)
    Kst = bk.kstar_combined(Kx if NxA_u + NxA_b + NxB > 0 else 1.0,
                            Ky if p_ext > 0 else 1.0,
                            Kxy if NxyA + NxyB > 0 else 1.0)
    Nx_cr_c *= Kst; Nx_cr_b *= Kst; p_cr *= Kst; Nxy_cr *= Kst

    # ---- combined-load eigenvalue (SP-8007 linear interaction, Eqs. 41-47)
    ratios_A = []
    ratios_B = []
    if NxA_u > 0: ratios_A.append(NxA_u / Nx_cr_c)      # R_c  (Eq. 42)
    if NxA_b > 0: ratios_A.append(NxA_b / Nx_cr_b)      # R_b  (Eq. 43)
    if NxyA > 0: ratios_A.append(NxyA / Nxy_cr)         # R_t  (Eq. 47)
    if NxB > 0: ratios_B.append(NxB / Nx_cr_c)
    if NxB_relief < 0: ratios_B.append(NxB_relief / Nx_cr_c)  # tension credit
    if NxyB > 0: ratios_B.append(NxyB / Nxy_cr)
    if p_ext > 0: ratios_B.append(p_ext / p_cr)         # R_p  (Eq. 45);
    # pressure sits in Set B (fixed) per loads.py assumption

    lam = _interaction_lambda(ratios_A, ratios_B, case.fs_general)
    margins.append(Margin(lam - 1.0,
                   f"general instability ({crit_label}); "
                   f"K*={Kst:.3f}, gamma_ax={g_ax:.3f}"))
    if p_ext > 0 and not ratios_A:
        # pure external pressure case: margin directly on pressure
        margins.append(Margin(p_cr / (case.fs_pressure * p_ext) - 1.0,
                       f"external pressure buckling (p_cr={p_cr:.4g})"))

    # ------------------------------- 3/4. PANEL (inter-ring) + WIDE COLUMN
    if struct.rings is not None:
        Lr = struct.rings.spacing
        # panel instability: smeared stringers, cylinder of length = Lr,
        # simple support at ring lines (PANDA2 Sec. 12.1(a)/19.6 model 2)
        Nx_cr_p, mp2, np2 = bk.ortho_axial_Nx_cr(w_str, r, Lr)
        Nx_cr_p *= (kd.STIFFENED_AXIAL if struct.stringers else
                    kd.gamma_axial_orthotropic(r, w_str.Ex, w_str.Ey,
                                               w_str.Dx, w_str.Dy))
        Nx_cr_p *= Kst
        lam_p = _interaction_lambda(
            [x / Nx_cr_p for x in (NxA_u + NxA_b,) if x > 0],
            [NxB / Nx_cr_p] if NxB > 0 else [], case.fs_general)
        margins.append(Margin(lam_p - 1.0,
                       f"panel (inter-ring) instability, smeared stringers "
                       f"(m={mp2}, n={np2}, L={Lr:g})"))

        if struct.stringers is not None:
            # wide-column check, curvature neglected (PANDA2 Sec. 16)
            N_wc = bk.wide_column_Ncr(w_str, Lr) * Kst
            lam_wc = _interaction_lambda(
                [(NxA_u + NxA_b) / N_wc] if NxA_u + NxA_b > 0 else [],
                [NxB / N_wc] if NxB > 0 else [], case.fs_general)
            margins.append(Margin(lam_wc - 1.0,
                           "wide-column buckling between rings "
                           "(m=1, curvature neglected)"))

    # ------------------------------------------- 5. LOCAL SKIN BUCKLING
    a_bay, b_bay = struct.bay()
    if struct.is_stiffened:
        # skin's share of the membrane load: stiffness-proportional split.
        # ASSUMPTION: PANDA2 computes the exact pre-buckling redistribution
        # (SUBROUTINE FORCES); the stiffness-ratio split below is the
        # standard first-order approximation for the same physics.
        shx = A_skin[0, 0] / w_full.Ex     # axial skin share
        shy = A_skin[1, 1] / w_full.Ey     # hoop skin share
        D11, D12 = D_skin[0, 0], D_skin[0, 1]
        D22, D66 = D_skin[1, 1], D_skin[2, 2]
        NxA_sk = (NxA_u + NxA_b) * shx
        NxB_sk = ll["NxB"] * shx
        NyB_sk = max(ll["NyB"], 0.0) * shy + p_ext * r * shy
        Nxy_sk = (NxyA + NxyB)     # shear splits by Gxy share ~ skin-dominant
        lam_loc, det = bk.local_skin_eigenvalue(
            D11, D12, D22, D66, a_bay, b_bay,
            Nx=case.fs_local * NxA_sk + NxB_sk,
            Ny=NyB_sk, Nxy=case.fs_local * Nxy_sk)
        margins.append(Margin(lam_loc - 1.0,
                       f"local skin buckling in {a_bay:g} x {b_bay:g} bay "
                       f"(m={det.get('m','-')}, n={det.get('n','-')})"))

    # ------------------- 5b. DISCRETIZED SINGLE MODULE (BOSOR4-type)
    # PANDA2 "Model Type 2" [P2 Sec. 1.6.2]: the skin-stringer module cross
    # section discretized by the finite difference energy method of [B4]
    # (Bushnell, LMSC-D243605, 1972), harmonic axial variation, K1 + lam*K2
    # eigenproblem ([B4] Eq. 37, K3 = 0).  Local skin, stiffener-segment,
    # and wide-column (m = 1) modes all emerge from ONE model, with the
    # actual elastic restraint at the skin-web and web-flange junctures
    # replacing the assumed plate boundary conditions of checks 5-6.
    if use_module_fd and struct.stringers is not None:
        from . import module_fd as mfd
        cache = getattr(struct, "_module_cache", None)
        if cache is None:
            res = mfd.module_buckling_Nx_cr(struct.skin, struct.stringers,
                                            a_bay)
            struct._module_cache = cache = res if res is not None else "n/a"
            if res is not None:
                for wmsg in res[3].warnings:
                    notes.append("module_fd: " + wmsg)
        if cache == "n/a":
            notes.append(
                f"module_fd: stiffener shape '{struct.stringers.shape}' not "
                "supported by the discretized module; closed-form checks "
                "govern (README A-17)")
        else:
            Ncr_mod, m_mod, mode_lbl, _, _, _ = cache
            NxA_mod = NxA_u + NxA_b
            NxB_mod = ll["NxB"]
            lam_mod = _interaction_lambda(
                [max(NxA_mod, 0.0) / Ncr_mod],
                [NxB_mod / Ncr_mod], case.fs_local)
            margins.append(Margin(lam_mod - 1.0,
                           f"discretized module (BOSOR4-type FD energy, "
                           f"m={m_mod}, mode in {mode_lbl}) "
                           f"[B4 Eq. 37; P2 Sec. 1.6.2]"))

    # ------------------------------------------------- 6. CRIPPLING
    for stf, tag in ((struct.stringers, "stringer"), (struct.rings, "ring")):
        if stf is None:
            continue
        # axial strain compatibility: stiffener sees the smeared axial strain
        # e = N_total / Ex_smeared (membrane, first order)
        if tag == "stringer":
            N_tot = case.fs_crippling * (NxA_u + NxA_b) + ll["NxB"]
            e_ax = N_tot / w_full.Ex
        else:
            N_tot = case.fs_crippling * max(ll["NyA"], 0.0) \
                + max(ll["NyB"], 0.0) + p_ext * r
            e_ax = N_tot / w_full.Ey
        sigma = stf.E * e_ax                       # compressive stress (+)
        if sigma <= 0.0:
            continue
        nu_s = stf.E / (2.0 * stf.G) - 1.0         # from E = 2G(1+nu)
        segs = []                                   # (width, thick, kind)
        if stf.shape == "blade":
            segs.append((stf.h_web, stf.t_web, "end"))       # free edge
        elif stf.shape in ("T", "J", "I"):
            segs.append((stf.h_web, stf.t_web, "internal"))  # web bounded
            wf = stf.w_flange / (2.0 if stf.shape in ("T", "I") else 1.0)
            segs.append((wf, stf.t_flange, "end"))           # flange halves
        elif stf.shape == "hat":
            segs.append((stf.h_web, stf.t_web, "internal"))  # inclined webs
            segs.append((stf.w_base, stf.t_base, "internal"))  # crown
        for width, thick, kind in segs:
            if width <= 0 or thick <= 0:
                continue
            Dp = stf.E * thick ** 3 / (12.0 * (1.0 - nu_s ** 2))
            D66p = stf.G * thick ** 3 / 12.0
            if kind == "internal":
                Ncr = bk.crippling_internal_Ncr(Dp, nu_s * Dp, Dp, D66p, width)
            else:
                Ncr = bk.crippling_end_Ncr(Dp, D66p, width)
            N_applied = sigma * thick
            margins.append(Margin(Ncr / N_applied - 1.0,
                           f"crippling, {tag} {kind} segment "
                           f"(b={width:g}, t={thick:g}) [PANDA2 Sec. 15]"))
        # material compression allowable on the stiffener
        if math.isfinite(stf.Fcy):
            margins.append(Margin(stf.Fcy / sigma - 1.0,
                           f"{tag} compressive stress vs Fcy"))

    # ------------------------------------------------- 8. SKIN STRESS
    # membrane strains of the smeared wall under FS * limit loads
    Nx_s = case.fs_stress * (NxA_u + NxA_b) + ll["NxB"]
    # NOTE: hoop pressure (tension when internal) is already folded into NyB
    # by LaunchCondition.line_loads(), so no extra pressure term here.
    Ny_s = case.fs_stress * max(ll["NyA"], 0.0) + ll["NyB"]
    Nxy_s = case.fs_stress * NxyA + NxyB
    Am = np.array([[w_full.Ex, w_full.Exy, 0.0],
                   [w_full.Exy, w_full.Ey, 0.0],
                   [0.0, 0.0, w_full.Gxy]])
    # convert to physics sign (tension +) for stress recovery
    eps = np.linalg.solve(Am, np.array([-Nx_s, -Ny_s, Nxy_s]))
    for ply, s1, s2, s12 in struct.skin.ply_stresses(eps, np.zeros(3)):
        mat = ply.material
        checks = [(s1, mat.F1t, mat.F1c, "fiber"),
                  (s2, mat.F2t, mat.F2c, "transverse")]
        worst = math.inf; wl = ""
        for s, Ft, Fc, nm in checks:
            allow = Ft if s >= 0 else Fc
            if math.isfinite(allow) and abs(s) > 0:
                ms = allow / abs(s) - 1.0
                if ms < worst:
                    worst, wl = ms, f"{nm} stress ply@{ply.angle_deg:g}deg"
        if math.isfinite(mat.F12s) and abs(s12) > 0:
            ms = mat.F12s / abs(s12) - 1.0
            if ms < worst:
                worst, wl = ms, f"shear stress ply@{ply.angle_deg:g}deg"
        if wl:
            margins.append(Margin(worst, f"skin {wl} (max-stress criterion)"))

    # burst / hoop-tension check under internal pressure (pressure vessel!)
    if p_int > 0:
        Ny_hoop = p_int * r                     # tension
        eps_h = np.linalg.solve(Am, np.array([p_int * r / 2.0, Ny_hoop, 0.0]))
        worst = math.inf; wl = ""
        for ply, s1, s2, s12 in struct.skin.ply_stresses(eps_h, np.zeros(3)):
            mat = ply.material
            for s, F, nm in ((s1, mat.F1t if s1 >= 0 else mat.F1c, "fiber"),
                             (s2, mat.F2t if s2 >= 0 else mat.F2c, "transv")):
                if math.isfinite(F) and abs(s) > 0:
                    ms = F / (case.fs_pressure * abs(s)) - 1.0
                    if ms < worst:
                        worst, wl = ms, nm
        if wl:
            margins.append(Margin(worst,
                           f"internal-pressure membrane stress ({wl}), "
                           f"FS={case.fs_pressure}"))

    if verbose:
        for nt in notes:
            print("  " + nt)
    return margins


def vibration_check(struct: Structure, min_lat: float, min_ax: float):
    """Return (margins, shell_modes, f_lat, f_ax) for frequency requirements."""
    w_full = smear(struct.skin, struct.stringers, struct.rings)
    modes = vib.shell_modes(w_full, struct.radius, struct.length,
                            nonstructural_mass_per_area=(
                                struct.nonstructural_mass /
                                (2 * math.pi * struct.radius * struct.length)))
    f_lat, f_ax = vib.beam_modes(w_full, struct.radius, struct.length,
                                 nonstructural_mass=struct.nonstructural_mass,
                                 bc=struct.boundary)
    f_shell = modes[0][0] if modes else math.inf
    margins = [
        Margin(f_lat / min_lat - 1.0,
               f"lateral beam mode f={f_lat:.2f} Hz vs required "
               f"{min_lat:g} Hz ({struct.boundary})"),
        Margin(f_ax / min_ax - 1.0,
               f"axial beam mode f={f_ax:.2f} Hz vs required {min_ax:g} Hz"),
        Margin(f_shell / min_lat - 1.0,
               f"first shell mode f={f_shell:.2f} Hz "
               f"(m={modes[0][1]}, n={modes[0][2]}) vs {min_lat:g} Hz"),
    ]
    return margins, modes[:5], f_lat, f_ax
