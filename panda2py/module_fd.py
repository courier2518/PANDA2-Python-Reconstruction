"""
module_fd.py -- BOSOR4-type discretized single-panel-module analysis
(PANDA2 "Model Type 2").

Primary source, cited as [B4]:

    Bushnell, D., "Stress, Stability, and Vibration of Complex Branched
    Shells of Revolution: Analysis and User's Manual for BOSOR4,"
    LMSC-D243605, Lockheed Missiles & Space Co., March 1972.

together with [P2] (Bushnell, Computers & Structures 25(4), 1987), whose
Model Type 2 is exactly this analysis: "the panel module cross section is
divided into segments, each of which is discretized and analyzed via the
finite difference energy method [2].  Variation of deflection in the axial
direction is assumed to be harmonic ... many of the subroutines for
buckling and vibration analysis are taken from BOSOR4 and modified
slightly.  The modification is necessary to handle prismatic structures
instead of shells of revolution."  [P2 Sec. 1.6.2]

THE METHOD IN ONE PARAGRAPH
---------------------------
The cross section of one panel module (one bay of skin + one stiffener,
Figs. 1-2 of [P2]) is treated as the "meridian" of a prismatic structure
([B4] App. D: "BOSOR4 can be used for the stress, buckling and vibration
analysis of prismatic structures as well as shells of revolution").  The
axial direction plays the role of BOSOR4's circumferential coordinate, so
separation of variables

    u(x,s) = U(s) cos kx,   v(x,s) = V(s) sin kx,   w(x,s) = W(s) sin kx,
    k = m*pi/L                                                ([B4] Sec. 2.1)

removes x analytically; the harmonic variation supplies classical simple
support at the panel ends automatically ([B4] App. D: "the user has no
choice as to boundary conditions on the other two edges, as these are the
classical simple support conditions which result from the harmonic
variation").  The remaining 1-D problem along the cross-section arc length
s is discretized with BOSOR4's staggered finite-difference energy mesh:
W at mesh stations, U and V at half-stations between them, energy
evaluated at the element midpoint "E" and integrated by the trapezoidal
rule ([B4] Sec. 2.5.7, Eq. 87, Fig. 3), with "fictitious" W points beyond
the segment ends carrying the w'' stencil.  Junctures between segments
(skin-web, web-flange) and boundary conditions are linear constraint
equations on the end values u*, v*, w*, chi* ([B4] Sec. 1.4, 2.5.4);
BOSOR4 enforces them with Lagrange multipliers -- here we enforce the same
equations exactly by projecting onto the constraint null space, which is
algebraically equivalent and keeps the reduced pencil symmetric.  The
result is the eigenproblem

    K1 q + lambda K2 q = 0                       ([B4] Eq. 37 with K3 = 0)

(K3 vanishes because the module carries only "dead" in-plane axial load --
no live pressure -- so no variable-load terms enter quadratically).  It is
solved for the smallest positive lambda at each axial half-wave count m,
and minimized over m, mirroring BOSOR4's search over circumferential
wavenumber n ([B4] Sec. 2.6, 5.2).

WHAT THIS UPGRADES vs. THE CLOSED-FORM CHECKS
---------------------------------------------
The closed-form local-buckling and crippling checks (buckling.py) assume
each plate element buckles with an *assumed* boundary condition (simply
supported, or one edge free).  Here the skin, web, and flange(s) buckle
*together*: web rotation restrains (or destabilizes) the skin, the flange
restrains the web, and wide-column (m = 1) and local (m >> 1) modes come
out of the same model -- exactly the claim of [P2] Sec. 1.6.2 ("Both local
and wide-column instability can be handled with the same discretized
structural model").

ASSUMPTIONS / SCOPE (all flagged in README Sec. 5 as A-14..A-18)
----------------------------------------------------------------
* Flat-segment prismatic limit: segments are flat strips, i.e. the
  R -> infinity limit of [B4] App. D's "giant cylinder".  (Skin curvature
  over one bay of a large-radius vessel is negligible for LOCAL modes;
  general instability keeps its own curved-shell check in analysis.py.)
* Single harmonic => no in-plane shear Nxy in this model ([P2] Sec. 2:
  "BOSOR4 buckling analysis does not include in-plane shear") and each
  segment's laminate must be specially orthotropic (A16=A26=B16=B26=
  D16=D26 ~ 0); a warning is emitted otherwise and the sin/cos harmonic
  groups are decoupled by dropping those terms.
* Prebuckling state: uniform axial strain across the module (uniform end
  shortening), so each segment carries Nx0 proportional to its membrane
  stiffness -- consistent with the load-share assumption already used for
  the closed-form local-skin check, and with [B4]'s use of a known
  prestress state as coefficients in the quadratic form ([B4] Sec. 2.2).
* Supported stiffener shapes: 'blade', 'T', 'I' (I treated as T for the
  module: the faying flange is merged into the skin bay).  'hat' and 'J'
  fall back to the closed-form checks (documented).
* Dead loading only (K3 = 0); modes and eigenvalues are elastic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import scipy.linalg as sla

from .materials import Laminate
from .smeared import Stiffener


# =============================================================================
# geometry: the module cross-section as a set of flat "shell segments"
# =============================================================================
@dataclass
class Segment:
    """One flat strip of the module cross-section ("shell segment", [B4] 1.2).

    p0, p1  : (y, z) endpoints in the cross-section plane; s runs p0 -> p1.
    A, B, D : 3x3 CLT matrices of the strip's wall (== [B4] Eq. 10 C(i,j)).
    n_sta   : number of W mesh stations (odd numbers keep midpoints on
              stations).
    name    : label used in output / mode classification.
    """
    p0: Tuple[float, float]
    p1: Tuple[float, float]
    A: np.ndarray
    B: np.ndarray
    D: np.ndarray
    n_sta: int
    name: str
    rho_area: float = 0.0

    # filled in by the assembler ------------------------------------------
    iw: np.ndarray = field(default=None, repr=False)   # global ids of W dofs
    iu: np.ndarray = field(default=None, repr=False)   # global ids of U dofs
    iv: np.ndarray = field(default=None, repr=False)   # global ids of V dofs

    @property
    def length(self) -> float:
        return math.hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1])

    @property
    def tangent(self) -> Tuple[float, float]:
        L = self.length
        return ((self.p1[0] - self.p0[0]) / L, (self.p1[1] - self.p0[1]) / L)

    @property
    def normal(self) -> Tuple[float, float]:
        """n = x_hat cross t_hat: rotate the tangent +90 deg in the (y,z)
        plane, so the local triad (x, t, n) is right-handed and the rotation
        chi = dW/ds has one consistent global sense at junctures
        (constraint bookkeeping per [B4] Sec. 1.4)."""
        ty, tz = self.tangent
        return (-tz, ty)

    def check_orthotropy(self) -> bool:
        """Single-harmonic separation of variables requires specially
        orthotropic walls (see module docstring); [B4]'s sin n-theta /
        cos n-theta split makes the same demand of a shell of revolution."""
        tol = 1e-6 * max(abs(self.A[0, 0]), 1.0)
        told = 1e-6 * max(abs(self.D[0, 0]), 1.0)
        return (abs(self.A[0, 2]) < tol and abs(self.A[1, 2]) < tol and
                abs(self.D[0, 2]) < told and abs(self.D[1, 2]) < told)


@dataclass
class Constraint:
    """One linear constraint row  c . q = 0  (juncture compatibility or
    boundary condition).  BOSOR4 appends these with Lagrange multipliers
    ([B4] Sec. 2.4.4, 2.5.4); we later project onto their null space --
    the same constraint set, enforced exactly."""
    idx: List[int]
    coef: List[float]
    label: str = ""


class ModuleModel:
    """Discretized single-module model: assembly + eigen solution."""

    def __init__(self, segments: List[Segment]):
        self.segments = segments
        self.constraints: List[Constraint] = []
        self._number_dofs()
        self.warnings: List[str] = []
        for s in segments:
            if not s.check_orthotropy():
                self.warnings.append(
                    f"segment '{s.name}' is not specially orthotropic; "
                    "A16/A26/D16/D26 dropped (single-harmonic limitation, "
                    "[B4] Sec. 2.1 separation of variables)")

    # ------------------------------------------------------------- numbering
    def _number_dofs(self):
        """Per segment with N stations ([B4] Fig. 3):
             W : N + 2 dofs  (stations 0..N-1 plus one FICTITIOUS point
                              beyond each end -- they carry the w'' stencil
                              of the end elements)
             U : N + 1 dofs  (half-stations j = 0..N, half-station j lying
                              between W stations j-1 and j; j = 0 and j = N
                              are the half-stations adjoining the fictitious
                              W points)
             V : N + 1 dofs  (same layout as U)
        """
        n = 0
        for s in self.segments:
            N = s.n_sta
            s.iw = np.arange(n, n + N + 2); n += N + 2      # w_-1 .. w_N
            s.iu = np.arange(n, n + N + 1); n += N + 1      # u_0 .. u_N
            s.iv = np.arange(n, n + N + 1); n += N + 1
        self.ndof = n

    # ------------------------------------------------- end-value extractors
    # BOSOR4 writes constraints on the end values u*, v*, w*, chi*
    # ([B4] Sec. 1.4).  With the staggered mesh, W and its derivative live
    # naturally at the end station; U, V are averaged from the two
    # half-stations that straddle it (consistent with the element-midpoint
    # interpolation of [B4] Eq. 87).
    def _end_ops(self, seg: Segment, end: int):
        """Return dicts of {global dof: coefficient} for u*, v*, w*, chi*
        at end 0 (s = 0) or end 1 (s = L)."""
        N = seg.n_sta
        ell = seg.length / (N - 1)
        if end == 0:
            st = 1                     # index of w_0 inside iw (iw[0]=w_-1)
            um = (seg.iu[0], seg.iu[1])
            vm = (seg.iv[0], seg.iv[1])
        else:
            st = N                     # index of w_{N-1} inside iw
            um = (seg.iu[N - 1], seg.iu[N])
            vm = (seg.iv[N - 1], seg.iv[N])
        w_op = {seg.iw[st]: 1.0}
        # chi* = dW/ds by the central difference through the fictitious point
        chi_op = {seg.iw[st + 1]: 1.0 / (2 * ell),
                  seg.iw[st - 1]: -1.0 / (2 * ell)}
        u_op = {um[0]: 0.5, um[1]: 0.5}
        v_op = {vm[0]: 0.5, vm[1]: 0.5}
        return u_op, v_op, w_op, chi_op

    # ---------------------------------------------------------- constraints
    def _add(self, op_terms, label):
        idx, coef = [], []
        for d, c in op_terms.items():
            if abs(c) > 0:
                idx.append(int(d)); coef.append(float(c))
        self.constraints.append(Constraint(idx, coef, label))

    def add_boundary(self, seg: Segment, end: int, kind: str):
        """Boundary condition at a segment end.
             'symmetry' : v* = 0, chi* = 0   (mid-bay symmetry plane,
                          [P2] 1.6.2: "symmetry conditions are applied
                          midway between stringers")
             'ss'       : w* = 0, v* = 0     (classical simple support --
                          used for validation against plate formulas)
             'free'     : no constraint      (natural BC emerges from the
                          energy minimization, [B4] Sec. 2.2)
        """
        u_op, v_op, w_op, chi_op = self._end_ops(seg, end)
        if kind == "symmetry":
            self._add(v_op, f"{seg.name} end{end}: v*=0 (sym)")
            self._add(chi_op, f"{seg.name} end{end}: chi*=0 (sym)")
        elif kind == "ss":
            self._add(w_op, f"{seg.name} end{end}: w*=0 (ss)")
            self._add(v_op, f"{seg.name} end{end}: v*=0 (ss)")
        elif kind == "free":
            pass
        else:
            raise ValueError(kind)

    @staticmethod
    def _merge(pos, neg):
        out = dict(pos)
        for d, c in neg.items():
            out[d] = out.get(d, 0.0) - c
        return out

    def _compat(self, opsA, segA, opsB, segB, tag):
        """The four juncture compatibility equations ([B4] Sec. 1.4,
        Table 1.1 style): axial u*, both global in-plane components of
        d = v* t + w* n, and rotation chi*, with zero reference-surface
        discontinuity (d1 = d2 = 0)."""
        ua, va, wa, ca = opsA
        ub, vb, wb, cb = opsB
        ta, na = segA.tangent, segA.normal
        tb, nb = segB.tangent, segB.normal
        self._add(self._merge(ua, ub), f"{tag}: u")
        for comp, lbl in ((0, "dy"), (1, "dz")):
            pos = {}
            for d, c in va.items(): pos[d] = pos.get(d, 0.0) + c * ta[comp]
            for d, c in wa.items(): pos[d] = pos.get(d, 0.0) + c * na[comp]
            neg = {}
            for d, c in vb.items(): neg[d] = neg.get(d, 0.0) + c * tb[comp]
            for d, c in wb.items(): neg[d] = neg.get(d, 0.0) + c * nb[comp]
            self._add(self._merge(pos, neg), f"{tag}: {lbl}")
        self._add(self._merge(ca, cb), f"{tag}: chi")

    def add_juncture(self, sa: Segment, ea: int, sb: Segment, eb: int):
        """Tie segment sa's end ea to segment sb's end eb."""
        self._compat(self._end_ops(sa, ea), sa, self._end_ops(sb, eb), sb,
                     f"junc {sa.name}-{sb.name}")

    def add_interior_attachment(self, sa: Segment, station: int,
                                sb: Segment, eb: int):
        """Attach segment sb's end eb to an INTERIOR station of sa (e.g.
        stringer web rooted at the middle of the skin bay)."""
        N = sa.n_sta
        ell = sa.length / (N - 1)
        st = station + 1                          # iw offset (fictitious at 0)
        wa = {sa.iw[st]: 1.0}
        ca = {sa.iw[st + 1]: 1.0 / (2 * ell), sa.iw[st - 1]: -1.0 / (2 * ell)}
        ua = {sa.iu[station]: 0.5, sa.iu[station + 1]: 0.5}
        va = {sa.iv[station]: 0.5, sa.iv[station + 1]: 0.5}
        self._compat((ua, va, wa, ca), sa, self._end_ops(sb, eb), sb,
                     f"attach {sb.name}@{sa.name}")

    # -------------------------------------------------------------- assembly
    def assemble(self, k: float, nx0: dict):
        """Assemble K1 (stiffness) and K2 (load-geometric) for axial
        wavenumber k = m*pi/L.

        Element energy per [B4] Sec. 2.5.7-2.5.8: the element is centered
        at W station i, its 7-dof vector is
            q_i = [w_{i-1}, u_i, v_i, w_i, u_{i+1}, v_{i+1}, w_{i+1}]
        ([B4] Eq. 88); at the energy point E,
            u  = (u_i + u_{i+1})/2,    u' = (u_{i+1} - u_i)/ell
        ([B4] Eq. 87, likewise v), and w, w', w'' come from the 3-point
        stencil ([B4] Eq. 9).  With the harmonic substitution the amplitude
        strains of a flat prismatic strip are
            eps_x   = -k U          kap_x  =  k^2 W
            eps_s   =  V'           kap_s  = -W''
            gam_xs  =  U' + k V     kap_xs = -2 k W'
        and the energy density is (1/2) eps^T [C] eps with [C] the ABD wall
        law ([B4] Eq. 10 == PANDA2 C(i,j)).  The s-integration is the
        trapezoidal rule ([B4] Sec. 2.2): weight ell at interior stations,
        ell/2 at the two end stations.  The common factor L/2 from the
        exact x-integration of sin^2/cos^2 multiplies K1 and K2 alike and
        is dropped (it cancels in the eigenvalue).

        The load-geometric matrix K2 comes from the prestress Nx0 acting
        through the quadratic rotation terms of the axial strain
        ([B4] Sec. 2.5.2, the chi^2/2-type terms of Eq. 39):
            (1/2) Nx0 (w,x^2 + v,x^2)  ->  (1/2) Nx0 k^2 (W^2 + V^2).
        nx0 maps segment name -> Nx0 per unit width (compression POSITIVE,
        consistent with buckling.py's sign convention).
        """
        n = self.ndof
        K1 = np.zeros((n, n))
        K2 = np.zeros((n, n))
        for seg in self.segments:
            N = seg.n_sta
            ell = seg.length / (N - 1)
            C = np.block([[seg.A, seg.B], [seg.B, seg.D]]).copy()
            # single-harmonic decoupling: drop anisotropic couplings that mix
            # the sin- and cos-groups (see module docstring)
            for r in (2, 5):
                for c in (0, 1, 3, 4):
                    C[r, c] = 0.0
                    C[c, r] = 0.0
            Nx0 = nx0.get(seg.name, 0.0)
            for i in range(N):                      # element at station i
                dof = np.array([seg.iw[i], seg.iu[i], seg.iv[i],
                                seg.iw[i + 1], seg.iu[i + 1], seg.iv[i + 1],
                                seg.iw[i + 2]])
                #    q = [w_{i-1}, u_i, v_i, w_i, u_{i+1}, v_{i+1}, w_{i+1}]
                Bm = np.zeros((6, 7))
                Bm[0, 1] = -k * 0.5; Bm[0, 4] = -k * 0.5           # eps_x
                Bm[1, 2] = -1.0 / ell; Bm[1, 5] = 1.0 / ell        # eps_s
                Bm[2, 1] = -1.0 / ell; Bm[2, 4] = 1.0 / ell        # gam: U'
                Bm[2, 2] = k * 0.5; Bm[2, 5] = k * 0.5             # gam: kV
                Bm[3, 3] = k * k                                    # kap_x
                Bm[4, 0] = -1.0 / ell ** 2; Bm[4, 3] = 2.0 / ell ** 2
                Bm[4, 6] = -1.0 / ell ** 2                          # kap_s
                Bm[5, 0] = k / ell; Bm[5, 6] = -k / ell             # kap_xs
                Gm = np.zeros((2, 7))
                Gm[0, 3] = 1.0                                      # W at E
                Gm[1, 2] = 0.5; Gm[1, 5] = 0.5                      # V at E
                wgt = ell if 0 < i < N - 1 else 0.5 * ell           # trapezoid
                K1[np.ix_(dof, dof)] += wgt * (Bm.T @ C @ Bm)
                K2[np.ix_(dof, dof)] += wgt * Nx0 * k * k * (Gm.T @ Gm)
        return K1, K2

    # ---------------------------------------------------------------- solve
    def eigen(self, k: float, nx0_unit: dict):
        """Smallest positive lambda of  K1 q = lambda K2 q  ([B4] Eq. 37,
        K3 = 0, dead load), with constraints C q = 0 enforced exactly by
        null-space projection (equivalent to [B4]'s Lagrange multipliers).

        Solved as the LARGEST eigenvalue mu of  K2r z = mu K1r z, i.e.
        lambda = 1/mu, because K1r is positive definite after constraints
        while K2r is only semi-definite (dofs like U carry no geometric
        energy).  Robust for these small dense pencils; BOSOR4's own choice
        was inverse power iteration with spectral shifts on banded storage
        ([B4] Sec. 2.6, Eqs. 106-108), targeting the same fundamental root.
        Returns (lambda_min, mode vector in full dofs) or (inf, None).
        """
        K1, K2 = self.assemble(k, nx0_unit)
        if self.constraints:
            C = np.zeros((len(self.constraints), self.ndof))
            for r, con in enumerate(self.constraints):
                C[r, con.idx] = con.coef
            Z = sla.null_space(C)
        else:
            Z = np.eye(self.ndof)
        K1r = Z.T @ K1 @ Z
        K2r = Z.T @ K2 @ Z
        K1r = 0.5 * (K1r + K1r.T)          # symmetrize round-off
        K2r = 0.5 * (K2r + K2r.T)
        try:
            mu, vec = sla.eigh(K2r, K1r)
        except (sla.LinAlgError, ValueError):
            return math.inf, None
        imax = int(np.argmax(mu))
        if mu[imax] <= 0:
            return math.inf, None
        return 1.0 / mu[imax], Z @ vec[:, imax]

    def minimize_over_m(self, L: float, nx0_unit: dict, m_max: int = 40):
        """lambda(m) for k = m*pi/L, minimized over the axial half-wave
        count m -- the prismatic analog of BOSOR4's minimization over
        circumferential wavenumber n ([B4] Sec. 5.2, 'Finding the Minimum
        Buckling Load').  Returns (lambda_min, m_min, mode, curve) with
        curve = [(m, lambda)] kept for plotting."""
        best = (math.inf, 0, None)
        curve = []
        for m in range(1, m_max + 1):
            lam, mode = self.eigen(m * math.pi / L, nx0_unit)
            curve.append((m, lam))
            if lam < best[0]:
                best = (lam, m, mode)
        return best[0], best[1], best[2], curve

    # -------------------------------------------------- mode classification
    def classify_mode(self, mode: np.ndarray) -> str:
        """Label the mode by where the normal-displacement action is --
        purely for the margin-table narrative."""
        if mode is None:
            return "n/a"
        best, name = 0.0, "?"
        for seg in self.segments:
            wmax = float(np.max(np.abs(mode[seg.iw[1:-1]])))
            if wmax > best:
                best, name = wmax, seg.name
        return name


# =============================================================================
# builder: skin + stringer -> module model
# =============================================================================
SUPPORTED_SHAPES = ("blade", "t", "tee", "i")


def build_module(skin: Laminate, stringer: Stiffener,
                 n_skin: int = 21, n_web: int = 9, n_flange: int = 7,
                 bc: str = "symmetry") -> Optional[ModuleModel]:
    """Build the single-module model of [P2] Figs. 1-2: one bay of skin of
    width = stringer spacing, the stringer web rooted at mid-bay, and (for
    T/I shapes) two outstanding flange halves at the web tip.  Boundary
    condition `bc` is applied at both skin edges ('symmetry' for the
    production check per [P2] 1.6.2; 'ss'/'free' available for validation).

    Returns None for unsupported stiffener shapes (hat, J) -- the caller
    falls back to the closed-form checks (README A-17).
    """
    shape = stringer.shape.lower()
    if shape not in SUPPORTED_SHAPES:
        return None
    b = stringer.spacing
    A, B, D = skin.abd()
    if n_skin % 2 == 0:
        n_skin += 1                     # keep the attachment on a station
    segs = [Segment((-b / 2, 0.0), (b / 2, 0.0), A, B, D, n_skin, "skin",
                    rho_area=skin.areal_density)]

    # isotropic stiffener strips: plate law from E, nu of the stiffener
    # material; nu inferred from E/G (G = E / 2(1 + nu))
    nu = stringer.E / (2.0 * stringer.G) - 1.0
    nu = min(max(nu, 0.0), 0.49)

    def iso_ABD(t):
        Q = np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0],
                      [0.0, 0.0, (1.0 - nu) / 2.0]]) * (
                          stringer.E / (1.0 - nu ** 2))
        return Q * t, np.zeros((3, 3)), Q * t ** 3 / 12.0

    h = stringer.h_web
    zdir = 1.0 if stringer.external else -1.0
    Aw, Bw, Dw = iso_ABD(stringer.t_web)
    web = Segment((0.0, 0.0), (0.0, zdir * h), Aw, Bw, Dw, n_web, "web",
                  rho_area=stringer.rho * stringer.t_web)
    segs.append(web)

    flanges = []
    if shape in ("t", "tee", "i") and stringer.w_flange > 0:
        Af, Bf, Df = iso_ABD(stringer.t_flange)
        half = stringer.w_flange / 2.0
        fl = Segment((0.0, zdir * h), (-half, zdir * h), Af, Bf, Df,
                     n_flange, "flange-L",
                     rho_area=stringer.rho * stringer.t_flange)
        fr = Segment((0.0, zdir * h), (half, zdir * h), Af, Bf, Df,
                     n_flange, "flange-R",
                     rho_area=stringer.rho * stringer.t_flange)
        segs += [fl, fr]
        flanges = [fl, fr]

    model = ModuleModel(segs)
    skin_seg = segs[0]
    # web rooted at the skin's central station ([B4] Sec. 1.4 juncture)
    model.add_interior_attachment(skin_seg, (n_skin - 1) // 2, web, 0)
    if flanges:
        model.add_juncture(web, 1, flanges[0], 0)
        model.add_juncture(web, 1, flanges[1], 0)
        model.add_boundary(flanges[0], 1, "free")
        model.add_boundary(flanges[1], 1, "free")
    else:
        model.add_boundary(web, 1, "free")      # blade tip free
    model.add_boundary(skin_seg, 0, bc)
    model.add_boundary(skin_seg, 1, bc)
    return model


def module_load_share(model: ModuleModel):
    """Uniform-axial-strain prebuckling state (README A-16): under unit
    axial strain each segment carries Nx0 = A11_seg; scaling so that the
    module's TOTAL running load (force per unit panel width) is 1 gives
        nx0_unit[seg] = A11_seg * b / sum_j (A11_j * width_j).
    Then the eigenvalue lambda from eigen() multiplies the total running
    load Nx directly.  Returns (nx0_unit, b_skin)."""
    skin = model.segments[0]
    b = skin.length
    EA = sum(s.A[0, 0] * s.length for s in model.segments)   # per unit x
    nx0 = {s.name: s.A[0, 0] * b / EA for s in model.segments}
    return nx0, b


def module_buckling_Nx_cr(skin: Laminate, stringer: Stiffener, L: float,
                          m_max: int = 40, n_skin: int = 21,
                          bc: str = "symmetry"):
    """Convenience wrapper: critical TOTAL running load Nx_cr (force per
    unit panel width, compression positive) of the discretized module over
    an axial length L (= ring spacing), minimized over m.

    Returns (Nx_cr, m, mode_label, model, mode, curve), or None if the
    stiffener shape is unsupported by the module model."""
    model = build_module(skin, stringer, n_skin=n_skin, bc=bc)
    if model is None:
        return None
    nx0_unit, _ = module_load_share(model)
    lam, m, mode, curve = model.minimize_over_m(L, nx0_unit, m_max=m_max)
    label = model.classify_mode(mode)
    return lam, m, label, model, mode, curve
