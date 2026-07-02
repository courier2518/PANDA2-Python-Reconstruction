"""
buckling.py -- Closed-form ("PANDA-type", Model Type 1) buckling analyses
==========================================================================

This module implements the buckling load calculations of the two source
documents:

(A) NASA SP-8007 (2020 Rev 2) closed forms
    - Isotropic cylinder, axial compression ......... Eqs. (1)-(10)
    - Isotropic cylinder, bending ................... Eqs. (13)-(15)
    - Isotropic cylinder, external pressure ......... Eqs. (19)-(29)
    - Isotropic cylinder, torsion ................... Eqs. (33)-(38)
    - Pressurized cylinder compression/bending ...... Eqs. (48)-(51)
    - ORTHOTROPIC/STIFFENED cylinder (smeared),
      axial compression determinant formula ......... Eqs. (52)-(59)
      external/hydrostatic pressure ................. Eqs. (64)-(65)

(B) PANDA2 (Bushnell, Computers & Structures 25(4), 1987) Model-Type-1
    closed-form analyses
    - Local skin buckling between stiffeners (simply supported orthotropic
      plate; PANDA2 Sec. 12.1(a): "local buckling (between adjacent
      stringers and adjacent rings)")
    - Crippling of stiffener segments (PANDA2 Sec. 15: internal segments as
      "infinitely long axially compressed plates simply supported along
      their two opposite long edges"; end segments with one free edge)
    - Wide-column / inter-ring panel buckling (PANDA2 Sec. 16: "The number
      of axial halfwaves is restricted to one"; curvature neglected)
    - Transverse-shear-deformation knockdown (PANDA2 Eqs. 8.3-8.6,
      Timoshenko form)
    - In-plane-shear knockdown philosophy (PANDA2 Eq. 11.1)

Sign convention: compressive line loads Nx, Ny POSITIVE here (buckling
convention), matching how SP-8007 writes its equations.  The loads module
converts from the physics convention.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .smeared import SmearedWall


# =============================================================================
# (A.1)  Isotropic unstiffened cylinder -- SP-8007 Section 4.1.1
# =============================================================================
def iso_axial_Nx_cr(E, nu, t, r, L, gamma):
    """Critical axial line load of an isotropic cylinder, SP-8007 Eqs. (1)-(6).

    Nx = kx * pi^2 * D / L^2                                   (Eq. 1)
    kx = m^2 (1+beta^2)^2 + 12 (gamma Z)^2 / (pi^4 m^2 (1+beta^2)^2)  (Eq. 2)
    D  = E t^3 / (12 (1 - nu^2))                               (Eq. 3)
    Z  = L^2 sqrt(1-nu^2) / (r t)                              (Eq. 4)
    beta = n L / (m pi r)                                      (Eq. 5)

    The knockdown gamma multiplies Z inside the curvature term exactly as
    SP-8007 places it ("The buckling knockdown factor gamma has been added to
    the second term in Eq. 2").  We minimize Eq. 2 over integer m >= 1 and
    integer n >= 0 (n = 0 is the axisymmetric mode).

    For moderately long cylinders (gamma*Z > 2.85) the minimum approaches
    kx = (4 sqrt(3)/pi^2) * gamma * Z  (Eq. 6), i.e. the familiar
    sigma_x = 0.605 gamma E t / r  (Eq. 8, nu = 0.3); we use the full
    minimization and fall back to Eq. 6 as a floor-check.

    Returns (Nx_cr, m, n).
    """
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))          # Eq. 3
    Z = L ** 2 * math.sqrt(1.0 - nu ** 2) / (r * t)    # Eq. 4
    gZ = gamma * Z

    best = (math.inf, 1, 0)
    # Search ranges: m up to enough halfwaves that short-wave modes are
    # captured (classical axisymmetric halfwave length ~ 1.72 sqrt(rt)).
    m_max = max(10, int(2 * L / (1.7 * math.sqrt(r * t))) + 5)
    n_max = max(10, int(2 * math.pi * r / (1.7 * math.sqrt(r * t))) + 5)
    for m in range(1, m_max + 1):
        for n in range(0, n_max + 1):
            beta = n * L / (m * math.pi * r)           # Eq. 5
            one_b2 = (1.0 + beta ** 2) ** 2
            kx = m ** 2 * one_b2 + 12.0 * gZ ** 2 / (math.pi ** 4 * m ** 2 * one_b2)  # Eq. 2
            Nx = kx * math.pi ** 2 * D / L ** 2        # Eq. 1
            if Nx < best[0]:
                best = (Nx, m, n)

    # Moderately-long-cylinder floor, Eq. 6/7:  sigma = gamma E t / (r sqrt(3(1-nu^2)))
    if gZ > 2.85:
        Nx_eq7 = gamma * E * t ** 2 / (r * math.sqrt(3.0 * (1.0 - nu ** 2)))  # Eq. 7 * t
        if Nx_eq7 < best[0]:
            best = (Nx_eq7, best[1], best[2])
    return best


def iso_lateral_pressure_cr(E, nu, t, r, L, gamma):
    """Critical LATERAL external pressure, SP-8007 Eqs. (19)-(20) & (26)-(29).

    p r L^2/(pi^2 D) = ky = (1/beta^2)[(1+beta^2)^2 + 12 gamma^2 Z^2 /
                                        (pi^4 (1+beta^2)^2)]     (Eq. 20)
    with m = 1 ("In the case of lateral pressure, m is equal to unity while
    n must be varied ... but not less than 2").  Note gamma enters SQUARED
    (Eq. 20 text: "The term gamma^2 has been added"), and SP-8007 Eq. 28
    recommends sqrt(gamma) = 0.75 => gamma = 0.5625 for moderate length,
    or gamma = 0.90 (Eq. 29) for very long, oval-mode (n = 2) cylinders
    (Eq. 27:  p_cr = gamma E /(4 (1-nu^2)) (t/r)^3).

    Returns (p_cr, n).
    """
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    Z = L ** 2 * math.sqrt(1.0 - nu ** 2) / (r * t)
    m = 1
    best = (math.inf, 2)
    n_max = max(20, int(3 * math.pi * r / (1.7 * math.sqrt(r * t))) + 5)
    for n in range(2, n_max + 1):
        beta = n * L / (m * math.pi * r)
        one_b2 = (1.0 + beta ** 2) ** 2
        ky = (one_b2 + 12.0 * (gamma * Z) ** 2 /
              (math.pi ** 4 * one_b2)) / beta ** 2               # Eq. 20
        p = ky * math.pi ** 2 * D / L ** 2 / r                    # Eq. 19, Ny=p r
        if p < best[0]:
            best = (p, n)
    # Long-cylinder oval-mode floor, Eq. 27 (use gamma = 0.90 per Eq. 29
    # only if the caller passed that; here we just evaluate with given gamma)
    p_oval = gamma * E * (t / r) ** 3 / (4.0 * (1.0 - nu ** 2))   # Eq. 27
    if p_oval < best[0]:
        best = (p_oval, 2)
    return best


def iso_hydrostatic_pressure_cr(E, nu, t, r, L, gamma):
    """Critical HYDROSTATIC pressure, SP-8007 Eqs. (21)-(22).

    Same as lateral but the leading 1/beta^2 becomes 1/(beta^2 + 1/2)
    ("the factor beta^2 before the bracketed expression ... is replaced by
    (beta^2 + 1/2)") and m is searched as well ("the value of m should be
    varied along with n").  Returns (p_cr, m, n).
    """
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    Z = L ** 2 * math.sqrt(1.0 - nu ** 2) / (r * t)
    best = (math.inf, 1, 2)
    n_max = max(20, int(3 * math.pi * r / (1.7 * math.sqrt(r * t))) + 5)
    for m in range(1, 8):
        for n in range(2, n_max + 1):
            beta = n * L / (m * math.pi * r)
            one_b2 = (1.0 + beta ** 2) ** 2
            kp = (one_b2 + 12.0 * (gamma * Z) ** 2 /
                  (math.pi ** 4 * one_b2)) / (beta ** 2 + 0.5)    # Eq. 22
            p = kp * math.pi ** 2 * D / (L ** 2) / r
            if p < best[0]:
                best = (p, m, n)
    return best


def iso_torsion_Tcr(E, nu, t, r, L, gamma34=0.67, gamma_long=0.80):
    """Critical torque of an isotropic cylinder, SP-8007 Eqs. (33)-(39).

    Moderately long (Eq. 34):
        tau_cr = 0.747 gamma^(3/4) E / [ (r/t)^(5/4) (L/r)^(1/2) ]
        with gamma^(3/4) = 0.67 recommended (Eq. 35).
    Very long, n = 2 mode (Eq. 36):
        tau_cr = gamma E / (3 sqrt(2) (1-nu^2)^(3/4)) * (t/r)^(3/2),
        gamma = 0.80 (Eq. 38).
    T_cr = 2 pi r^2 t tau_cr  (Eq. 39 gives T = 2 pi r tau; SP-8007 writes
    T_cr = 2 pi r tau_cr with tau in force/length -- we carry tau as STRESS,
    so torque = tau * t * 2 pi r^2.)

    Very-short-cylinder floor: kxy -> 5.34 (flat SS plate in shear; SP-8007
    Sec. 4.1.1.4 text).  We take the minimum of the applicable regimes.
    Returns (T_cr, tau_cr, regime_string).
    """
    Z = L ** 2 * math.sqrt(1.0 - nu ** 2) / (r * t)
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))

    # Eq. 33/34: moderately long regime (straight-line part of Fig. 4-4)
    tau_mod = 0.747 * gamma34 * E / ((r / t) ** 1.25 * (L / r) ** 0.5)  # Eq. 34
    # Eq. 36: very long regime, n=2 ovalization
    tau_long = gamma_long * E * (t / r) ** 1.5 / (3.0 * math.sqrt(2.0)
                                                  * (1 - nu ** 2) ** 0.75)
    # Short-cylinder flat-plate floor: kxy = 5.34 -> Nxy = 5.34 pi^2 D/L^2
    tau_plate = 5.34 * math.pi ** 2 * D / (L ** 2 * t)

    # Regime boundary from SP-8007: very long when gamma*Z > 78 (r/t)^2 (1-nu^2)
    if Z > 78.0 * (r / t) ** 2 * (1.0 - nu ** 2):
        tau = tau_long
        regime = "very long (n=2), gamma=0.80 (Eq. 36/38)"
    else:
        tau = tau_mod
        regime = "moderately long, gamma^(3/4)=0.67 (Eq. 34/35)"
        if tau_plate > tau_mod and Z < 50:
            # short cylinder: Eq.34 underestimates; plate value governs shape
            tau = max(tau_mod, min(tau_plate, tau_mod))  # keep conservative
    T = tau * t * 2.0 * math.pi * r ** 2
    return T, tau, regime


def delta_gamma_pressurized(p, E, r, t):
    """Increase in axial-compression knockdown, Delta-gamma, for INTERNAL
    pressure -- SP-8007 Eqs. (48)-(49) and Figure 4-5.

    SP-8007 provides Delta-gamma ONLY as a design chart (Fig. 4-5,
    log-log axes of Delta-gamma vs X = (p/E)(r/t)^2).  ASSUMPTION: we use a
    piecewise power-law digitization of that lower-bound curve; the classical
    curve rises from ~0.02 at X = 0.01 to ~0.2 at X = 1 and saturates near
    0.3 above X ~ 3 (it cannot exceed 1 - gamma).  This digitization follows
    the widely reproduced SP-8007 Fig. 4-5 shape and is flagged in the README
    as an approximation the user may disable with --no-pressure-stabilization.
    """
    if p <= 0.0:
        return 0.0
    X = (p / E) * (r / t) ** 2
    if X <= 0.0:
        return 0.0
    # piecewise log-log fit to Fig. 4-5 (conservative reading of the curve)
    if X < 0.01:
        dg = 0.019 * (X / 0.01) ** 0.8       # fade to zero below chart range
    elif X < 1.0:
        dg = 0.019 * (X / 0.01) ** 0.50      # ~ sqrt slope through mid-chart
    else:
        dg = min(0.19 * X ** 0.30, 0.30)     # gentle rise, capped at 0.30
    return dg


# =============================================================================
# (A.2)  Orthotropic / stiffened cylinder (smeared) -- SP-8007 Sec. 4.1.2
# =============================================================================
def _A_matrix(w: SmearedWall, r: float, L: float, m: int, n: int) -> np.ndarray:
    """Assemble the 3x3 Donnell-type operator matrix of SP-8007 Eqs. (54)-(59).

    A11 = Ex (m pi/L)^2 + Gxy (n/r)^2                            (Eq. 54)
    A22 = Ey (n/r)^2 + Gxy (m pi/L)^2                            (Eq. 55)
    A33 = Dx (m pi/L)^4 + Dxy (m pi/L)^2 (n/r)^2 + Dy (n/r)^4
          + Ey/r^2 + 2 Cy n^2 / r^3 + 2 Cxy (m pi/L)^2 / r       (Eq. 56)
    A12 = A21 = (Exy + Gxy)(m pi/L)(n/r)                         (Eq. 57)
    A23 = A32 = (Cxy + 2 Kxy)(m pi/L)^2 (n/r) + Ey n / r^2
          + Cy (n/r)^3                                           (Eq. 58)
    A13 = A31 = Exy (m pi)/(r L) + Cx (m pi/L)^3
          + (Cxy + 2 Kxy)(m pi/L)(n/r)^2                         (Eq. 59)
    """
    lm = m * math.pi / L          # axial wavenumber, (m pi / L)
    ln = n / r                    # circumferential wavenumber, (n / r)

    A11 = w.Ex * lm ** 2 + w.Gxy * ln ** 2
    A22 = w.Ey * ln ** 2 + w.Gxy * lm ** 2
    A12 = (w.Exy + w.Gxy) * lm * ln
    A33 = (w.Dx * lm ** 4 + w.Dxy * lm ** 2 * ln ** 2 + w.Dy * ln ** 4
           + w.Ey / r ** 2 + 2.0 * w.Cy * n ** 2 / r ** 3
           + 2.0 * w.Cxy * lm ** 2 / r)
    A23 = ((w.Cxy + 2.0 * w.Kxy) * lm ** 2 * ln
           + w.Ey * n / r ** 2 + w.Cy * ln ** 3)
    A13 = (w.Exy * lm / r + w.Cx * lm ** 3
           + (w.Cxy + 2.0 * w.Kxy) * lm * ln ** 2)

    return np.array([[A11, A12, A13],
                     [A12, A22, A23],
                     [A13, A23, A33]])


def _reduced_stiffness(A: np.ndarray) -> float:
    """The 'condensed' radial stiffness of the mode:

        S(m,n) = det(A) / det(A[0:2,0:2])

    which is exactly the ratio SP-8007 writes in Eq. (52); Eq. (53) is its
    algebraic expansion.  Physically: the u,v membrane displacements are
    condensed out, leaving the radial (w) stiffness of the (m, n) mode.
    """
    det2 = A[0, 0] * A[1, 1] - A[0, 1] ** 2
    if det2 <= 0.0:
        return math.inf
    return float(np.linalg.det(A)) / det2


def ortho_axial_Nx_cr(w: SmearedWall, r: float, L: float,
                      m_max: int = 30, n_max: int = 30):
    """Orthotropic (smeared-stiffener) cylinder, axial compression.

    SP-8007 Eq. (52):  Nx = (L/(m pi))^2 * det(A)/det(A_2x2), minimized over
    m and n ("the values of m and n ... to be used are those that minimize
    the buckling load Nx").  SP-8007 notes accuracy degrades for n <= 4 vs
    Love/Sanders theory (10-40% error possible) -- flagged in the report if
    the critical n <= 4.

    Returns (Nx_cr, m, n).
    """
    best = (math.inf, 1, 4)
    for m in range(1, m_max + 1):
        lm2 = (m * math.pi / L) ** 2
        for n in range(0, n_max + 1):
            S = _reduced_stiffness(_A_matrix(w, r, L, m, n))
            Nx = S / lm2                                    # Eq. 52
            if Nx < best[0]:
                best = (Nx, m, n)
    return best


def ortho_pressure_cr(w: SmearedWall, r: float, L: float,
                      hydrostatic: bool = False,
                      m_max: int = 8, n_max: int = 40):
    """Orthotropic cylinder under external pressure, SP-8007 Eqs. (64)-(65).

    Lateral:      p_cr = min over n>=2 of  S(1, n) * r / n^2      (Eq. 64)
                  with m = 1 fixed ("m is equal to unity").
    Hydrostatic:  n^2 -> n^2 + (1/2)(m pi r/L)^2 and m searched.  (Eq. 65)

    Returns (p_cr, m, n).
    """
    best = (math.inf, 1, 2)
    m_range = range(1, m_max + 1) if hydrostatic else (1,)
    for m in m_range:
        for n in range(2, n_max + 1):
            S = _reduced_stiffness(_A_matrix(w, r, L, m, n))
            denom = n ** 2
            if hydrostatic:
                denom = n ** 2 + 0.5 * (m * math.pi * r / L) ** 2   # Eq. 65
            p = S * r / denom                                        # Eq. 64
            if p < best[0]:
                best = (p, m, n)
    return best


def ortho_torsion_Tcr(w: SmearedWall, r: float, L: float, knockdown=0.67):
    """Orthotropic cylinder torsion, SP-8007 Eq. (69) (coupling neglected):

        T_cr ~ 21.75 Dy^(5/8) [ (Ex Ey - Exy^2)/Ey ]^(3/8) r^(5/4) / L^(1/2)

    "the theoretical critical torsion load T_cr [is] multiplied by a factor
    of 0.67 for moderately long cylinders" (SP-8007 Sec. 4.1.2.5).
    ASSUMPTION: coupling coefficients are neglected in this closed form, as
    Eq. 69 requires; SP-8007 itself warns coupling can matter for closely
    ring-stiffened shells.  Returns knocked-down T_cr.
    """
    memb = (w.Ex * w.Ey - w.Exy ** 2) / w.Ey
    T = 21.75 * w.Dy ** 0.625 * memb ** 0.375 * r ** 1.25 / math.sqrt(L)  # Eq. 69
    return knockdown * T


# =============================================================================
# (B.1)  Local skin buckling between stiffeners (PANDA-type flat plate)
# =============================================================================
def plate_biaxial_Ncr(D11, D12, D22, D66, a, b, Rload=0.0,
                      m_max=20, n_max=8):
    """Simply supported specially-orthotropic plate under biaxial compression.

    Classical CLT result (Whitney; equivalent to PANDA2's closed-form local
    buckling model of the skin between adjacent stringers (width b) and rings
    (length a), Sec. 12.1(a)):

        lambda [ Nx (m pi/a)^2 + Ny (n pi/b)^2 ] =
           D11 (m pi/a)^4 + 2 (D12 + 2 D66)(m pi/a)^2 (n pi/b)^2
           + D22 (n pi/b)^4

    Rload = Ny/Nx (transverse-to-axial load ratio; both compression +).
    Returns (Nx_cr, m, n) for the axial component at buckling.
    """
    best = (math.inf, 1, 1)
    for m in range(1, m_max + 1):
        am = (m * math.pi / a) ** 2
        for n in range(1, n_max + 1):
            bn = (n * math.pi / b) ** 2
            num = D11 * am ** 2 + 2.0 * (D12 + 2.0 * D66) * am * bn + D22 * bn ** 2
            den = am + Rload * bn
            if den <= 0.0:
                continue
            Nx = num / den
            if Nx < best[0]:
                best = (Nx, m, n)
    return best


def plate_shear_Ncr(D11, D12, D22, D66, b):
    """Shear buckling of a LONG simply supported orthotropic plate of width b.

    Closed-form fits for the infinite-strip shear coefficient (Whitney,
    'Structural Analysis of Laminated Anisotropic Plates', after Seydel's
    classical solution -- the same closed-form family PANDA uses for its
    shear terms):

        theta = sqrt(D11 D22) / (D12 + 2 D66)
        theta >= 1:  Nxy_cr = (4 / b^2) (D11 D22^3)^(1/4)
                              * (8.125 + 5.045 / theta)
        theta <  1:  Nxy_cr = (4 / b^2) sqrt(D22 (D12 + 2 D66))
                              * (11.7 + 0.532 theta + 0.938 theta^2)

    Isotropic check: theta = 1 -> k = 13.17 -> Nxy = 4*D*13.17/b^2
    = 52.7 D/b^2 vs classical 5.34 pi^2 D/b^2 = 52.7 D/b^2.  Exact match.
    """
    Dstar = D12 + 2.0 * D66
    theta = math.sqrt(D11 * D22) / Dstar
    if theta >= 1.0:
        k = 8.125 + 5.045 / theta
        return (4.0 / b ** 2) * (D11 * D22 ** 3) ** 0.25 * k
    else:
        k = 11.7 + 0.532 * theta + 0.938 * theta ** 2
        return (4.0 / b ** 2) * math.sqrt(D22 * Dstar) * k


def local_skin_eigenvalue(D11, D12, D22, D66, a, b, Nx, Ny, Nxy):
    """Combined-load local buckling eigenvalue for the skin bay.

    PANDA2 folds in-plane shear into its discretized-model loads through a
    knockdown factor computed as eig(with shear)/eig(without) (Eq. 11.1).
    Here, in the same spirit, we combine the compression eigenvalue with the
    shear eigenvalue using the classical flat-plate interaction

        R_c + R_s^2 = 1        (Gerard & Becker, NACA TN 3781 lineage)

    which is standard for flat plates in combined compression + shear.
    Solving lambda (R_c + lambda R_s^2 = 1 with R linear in lambda):

        lambda = [ -rc + sqrt(rc^2 + 4 rs^2) ] / (2 rs^2),   rs != 0

    where rc = (Nx + R Ny weighting handled inside biaxial solve)/Ncr and
    rs = Nxy/Nxy_cr per unit load factor.  Returns (lambda, detail dict).
    Tension (negative compressive load) simply reduces rc.
    """
    detail = {}
    rs = 0.0
    if abs(Nxy) > 0.0:
        Nxy_cr = plate_shear_Ncr(D11, D12, D22, D66, b)
        rs = abs(Nxy) / Nxy_cr
        detail["Nxy_cr"] = Nxy_cr

    if Nx > 0.0:
        R = max(Ny, 0.0) / Nx
        Nx_cr, m, n = plate_biaxial_Ncr(D11, D12, D22, D66, a, b, Rload=R)
        rc = Nx / Nx_cr
        detail.update(Nx_cr=Nx_cr, m=m, n=n)
    elif Ny > 0.0:
        # transverse compression only: swap roles of the plate axes
        Ny_cr, m, n = plate_biaxial_Ncr(D22, D12, D11, D66, b, a, Rload=0.0)
        rc = Ny / Ny_cr
        detail.update(Ny_cr=Ny_cr, m=m, n=n)
    else:
        rc = 0.0

    if rs == 0.0 and rc == 0.0:
        return math.inf, detail
    if rs == 0.0:
        return 1.0 / rc, detail
    lam = (-rc + math.sqrt(rc ** 2 + 4.0 * rs ** 2)) / (2.0 * rs ** 2)
    return lam, detail


# =============================================================================
# (B.2)  Stiffener crippling (PANDA2 Sec. 15)
# =============================================================================
def crippling_internal_Ncr(D11, D12, D22, D66, b):
    """Crippling of an 'internal' stiffener segment (no free edge).

    PANDA2 Sec. 15(a): internal segments buckle "as if they are infinitely
    long axially compressed plates simply supported along their two opposite
    long edges."  For a long specially-orthotropic SS-SS plate the classical
    minimum (over continuous halfwave length) is

        Nx_cr = (2 pi^2 / b^2) [ sqrt(D11 D22) + D12 + 2 D66 ]

    Isotropic check: -> 4 pi^2 D / b^2, the k = 4 textbook value.  Correct.
    """
    return (2.0 * math.pi ** 2 / b ** 2) * (math.sqrt(D11 * D22) + D12 + 2.0 * D66)


def crippling_end_Ncr(D11, D66, b, halfwave_len=None):
    """Crippling of an 'end' segment (one long edge free, one supported).

    PANDA2 Sec. 15(b): end segments have one free edge and are assumed to
    buckle with "the number of axial half-waves ... the same as that for the
    interior segment to which the end segment is attached."  The classical
    SS-free long-plate result (Timoshenko) is

        Nx_cr = 12 D66 / b^2 + pi^2 D11 / l^2

    where l is the axial halfwave length (the second term vanishes for a very
    long plate).  Isotropic check of the first term:
    12 D66/b^2 = G t^3/b^2 ~ 0.425 pi^2 D / b^2, the textbook k = 0.425. OK.
    If halfwave_len is None we conservatively drop the D11 term.
    """
    N = 12.0 * D66 / b ** 2
    if halfwave_len:
        N += math.pi ** 2 * D11 / halfwave_len ** 2
    return N


# =============================================================================
# (B.3)  Wide-column / inter-ring panel buckling (PANDA2 Sec. 16)
# =============================================================================
def wide_column_Ncr(w_stringers_only: SmearedWall, L_ring: float):
    """Euler wide-column buckling of the skin+stringer panel between rings.

    PANDA2 Sec. 16: wide-column buckling of a single panel module with "the
    number of axial halfwaves restricted to one" and curvature neglected
    (Sec. 12.1: "curvature is neglected in the calculation in (c) and
    included in ... (d)" -- the smeared general-instability model is the
    curvature-included check, which we also run).

    The wide column bends about its own NEUTRAL axis, so the smeared bending
    stiffness about the skin reference surface must be reduced by the
    coupling term (standard reduced bending stiffness):

        EI_eff (per unit width) = Dx - Cx^2 / Ex
        N_wc = pi^2 * EI_eff / L_ring^2          (m = 1 Euler, SS at rings)
    """
    EI = w_stringers_only.Dx - w_stringers_only.Cx ** 2 / w_stringers_only.Ex
    return math.pi ** 2 * EI / L_ring ** 2


# =============================================================================
# (B.4)  Transverse shear deformation knockdown (PANDA2 Eqs. 8.3-8.6)
# =============================================================================
def transverse_shear_K(N_euler: float, t_eff: float, G_eff: float,
                       shape_factor: float = 1.2) -> float:
    """Timoshenko transverse-shear knockdown, PANDA2 Eq. (8.3):

        K = 1 / [ 1 + n * N_euler / (T_eff * G_eff) ]

    'n is a shape factor (1.2 for homogeneous sheet); N(EULER) is the
    critical axial stress resultant from Kirchhoff theory; T_eff is the
    effective wall thickness ...; G_eff is the effective transverse shear
    stiffness' (paper, Sec. 8.2).
    """
    if not math.isfinite(N_euler) or N_euler <= 0.0:
        return 1.0
    return 1.0 / (1.0 + shape_factor * N_euler / (t_eff * G_eff))


def kstar_combined(Kx: float, Ky: float, Kxy: float) -> float:
    """Combined ('effective') transverse-shear knockdown, PANDA2 Eq. (8.6):

        (1 - K*)^2 = (1 - Kx)^2 + (1 - Ky)^2 + (1 - Kxy)^2

    derived from the quadratic interaction assumption of Eq. (8.5).
    Directions with no load contribute K = 1 (zero deficit).  K* floored
    at 0 for numerical safety.
    """
    deficit = math.sqrt((1 - Kx) ** 2 + (1 - Ky) ** 2 + (1 - Kxy) ** 2)
    return max(0.0, 1.0 - deficit)
