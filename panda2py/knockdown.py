"""
knockdown.py -- Empirical knockdown (correlation) factors, NASA SP-8007
========================================================================

"A correlation factor used by designers to account for the difference
between classical buckling theory and experimental results" (SP-8007
Sec. 2, definitions).  All equation numbers below refer to
NASA SP-8007 (2020 Rev 2).

Implemented:
  gamma_axial_isotropic ......... Eqs. (9)-(10)   [1 - 0.901(1 - e^-phi)]
  gamma_bending_isotropic ....... Eqs. (14)-(15)  [1 - 0.731(1 - e^-phi)]
  gamma_axial_orthotropic ....... Eqs. (60)-(61)  [phi with radii of gyration]
  gamma_bending_orthotropic ..... Eqs. (62)-(63)
  Fixed factors (SP-8007 recommendations):
    STIFFENED_AXIAL   = 0.65  ("a knockdown factor of 0.65 is recommended"
                               for closely spaced, moderately large
                               stiffeners, Sec. 4.1.2.1, superseding the
                               1968 SP-8007 value of 0.75)
    STIFFENED_BENDING = 0.75  (Sec. 4.1.2.2)
    PRESSURE          = 0.75  ("multiplied by a factor of 0.75", Sec. 4.1.2.3;
                               for the ISOTROPIC moderate-length lateral/
                               hydrostatic closed forms SP-8007 Eq. 28 gives
                               sqrt(gamma) = 0.75 -> gamma = 0.5625 because
                               gamma enters Eq. 20/22 squared)
    PRESSURE_ISO_GAMMA= 0.5625 (Eq. 28)
    PRESSURE_OVAL     = 0.90  (Eq. 29, long-cylinder n=2 mode)
    TORSION           = 0.67  (Eq. 35 as gamma^(3/4); also the multiplier
                               recommended for orthotropic torsion,
                               Sec. 4.1.2.5)
    TORSION_LONG      = 0.80  (Eq. 38)
"""

from __future__ import annotations
import math

# ---- fixed recommended factors (see module docstring for sources) ----------
STIFFENED_AXIAL = 0.65
STIFFENED_BENDING = 0.75
PRESSURE = 0.75
PRESSURE_ISO_GAMMA = 0.5625
PRESSURE_OVAL = 0.90
TORSION = 0.67          # applied as gamma^(3/4) in Eq. 34
TORSION_LONG = 0.80


def gamma_axial_isotropic(r: float, t: float) -> float:
    """SP-8007 Eqs. (9)-(10): axial compression, unstiffened isotropic.

        gamma = 1 - 0.901 (1 - e^-phi),  phi = (1/16) sqrt(r/t),  r/t < 1500

    SP-8007 cautions the correlation is unverified for L/r > 5 and r/t > 1500
    (caller should warn; see margins.py checks).
    """
    phi = math.sqrt(r / t) / 16.0
    return 1.0 - 0.901 * (1.0 - math.exp(-phi))


def gamma_bending_isotropic(r: float, t: float) -> float:
    """SP-8007 Eqs. (14)-(15): bending, unstiffened isotropic.

        gamma = 1 - 0.731 (1 - e^-phi),  phi = (1/16) sqrt(r/t)

    'the correlation factor for bending is greater than that for compression
    due to the reduced imperfection sensitivity exhibited by cylinders in
    bending.'
    """
    phi = math.sqrt(r / t) / 16.0
    return 1.0 - 0.731 * (1.0 - math.exp(-phi))


def _phi_orthotropic(r: float, Ex: float, Ey: float,
                     Dx: float, Dy: float) -> float:
    """SP-8007 Eq. (61)/(63): phi for layered/orthotropic walls.

        phi = (1/29.8) * sqrt( r / rho_g ),
        rho_g = [ Dx Dy / (Ex Ey) ]^(1/4)  (geometric-mean radius of gyration
        -- SP-8007: 'with the thickness t replaced by the geometric mean of
        the radii of gyration for the axial and circumferential directions')

    Consistency check vs Eq. 10: isotropic wall has D/Ebar = t^2/12,
    rho_g = t/sqrt(12); then (1/29.8) sqrt(r sqrt(12)/t) = (1.862/29.8)
    sqrt(r/t) = (1/16.0) sqrt(r/t).  Matches Eq. 10 exactly.
    """
    rho_g = (Dx * Dy / (Ex * Ey)) ** 0.25
    return math.sqrt(r / rho_g) / 29.8


def gamma_axial_orthotropic(r, Ex, Ey, Dx, Dy) -> float:
    """SP-8007 Eqs. (60)-(61): layered/unstiffened orthotropic, axial."""
    return 1.0 - 0.901 * (1.0 - math.exp(-_phi_orthotropic(r, Ex, Ey, Dx, Dy)))


def gamma_bending_orthotropic(r, Ex, Ey, Dx, Dy) -> float:
    """SP-8007 Eqs. (62)-(63): layered/unstiffened orthotropic, bending."""
    return 1.0 - 0.731 * (1.0 - math.exp(-_phi_orthotropic(r, Ex, Ey, Dx, Dy)))
