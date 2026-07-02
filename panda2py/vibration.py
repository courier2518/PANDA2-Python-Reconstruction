"""
vibration.py -- Free-vibration estimates for launch stiffness requirements
===========================================================================

SCOPE NOTE / ASSUMPTION (important, see README): neither PANDA2 nor
SP-8007 performs vibration analysis -- PANDA2 is a buckling/strength
optimizer and SP-8007 is a buckling design criteria monograph.  Launch
integration, however, imposes MINIMUM NATURAL FREQUENCY requirements on
payloads/stages (to avoid coupling with vehicle control and low-frequency
transient environments), so this module extends the SAME smeared Donnell
operator already built for buckling (SP-8007 Eqs. 54-59) to free vibration.
This is a mathematically consistent extension, not a reimplementation of
either document:

(1) SHELL ("breathing") MODES.  The condensed radial stiffness of mode
    (m, n) is S(m,n) = det(A)/det(A_2x2) -- the identical quantity SP-8007
    Eq. 52 divides by the load operator to get a buckling load.  Replacing
    the load operator with radial inertia (radial-inertia-dominant
    approximation, standard for Donnell shallow-shell vibration):

        rho_area * omega^2 = S(m, n)
        f_mn = sqrt(S / rho_area) / (2 pi)

    Tangential inertia is neglected (ASSUMPTION -- good for n >= 2 thin-
    shell modes; the n = 1 'beam' shell mode is better served by the beam
    model below).

(2) BEAM MODES.  The vessel as a whole is idealized as a uniform
    Euler-Bernoulli beam with the smeared axial stiffness:

        EI_beam  = pi r^3 * Ex_smeared      (thin ring: I = pi r^3 t_eq and
                                             E t_eq == Ex_smeared per width)
        EA_beam  = 2 pi r * Ex_smeared
        mu       = 2 pi r * rho_area (+ non-structural mass / L)

        lateral:  f = (lam_i^2 / 2 pi) sqrt(EI / (mu L^4))
                  lam_1 = 1.875 (cantilever, launch-typical), 4.730
                  (free-free), pi (pinned-pinned) -- selectable.
        axial:    f = (1 / 4L) sqrt(EA / mu)  (fixed-free rod, 1st mode)

    Default minimum-frequency checks: lateral >= 10 Hz, axial >= 25 Hz.
    ASSUMPTION: these defaults reflect commonly published launch-vehicle
    payload stiffness targets (user guides of contemporary US launchers);
    they are user-overridable via --min-lat-freq / --min-ax-freq and should
    always be replaced with the actual vehicle ICD values.
"""

from __future__ import annotations

import math
from .smeared import SmearedWall
from .buckling import _A_matrix, _reduced_stiffness

BEAM_LAMBDA1 = {
    "cantilever": 1.87510,   # fixed-free (payload cantilevered off adapter)
    "free-free": 4.73004,    # unconstrained flight article
    "pinned": math.pi,       # simply supported both ends
}


def shell_modes(w: SmearedWall, r: float, L: float,
                nonstructural_mass_per_area: float = 0.0,
                m_max: int = 6, n_max: int = 12):
    """Return sorted list of (f_Hz, m, n) shell breathing modes.

    Radial-inertia Donnell approximation (see module docstring):
        f = sqrt( S(m,n) / rho_area ) / (2 pi)
    """
    rho = w.rho_area + nonstructural_mass_per_area
    out = []
    for m in range(1, m_max + 1):
        for n in range(2, n_max + 1):      # n>=2: true shell-wall modes
            S = _reduced_stiffness(_A_matrix(w, r, L, m, n))
            if math.isfinite(S) and S > 0:
                out.append((math.sqrt(S / rho) / (2.0 * math.pi), m, n))
    out.sort()
    return out


def beam_modes(w: SmearedWall, r: float, L: float,
               nonstructural_mass: float = 0.0,
               bc: str = "cantilever"):
    """First lateral-bending and first axial beam-mode frequencies (Hz).

    EI and EA are formed from the smeared axial membrane stiffness Ex
    (units force/length), which already includes skin + smeared stringers:
        EI = pi r^3 Ex        EA = 2 pi r Ex
    Mass per length includes structure + any lumped non-structural mass
    spread uniformly (ASSUMPTION: uniform smear of non-structural mass;
    a tip mass on a cantilever would lower the true frequency -- flagged
    in output as an approximation).
    """
    EI = math.pi * r ** 3 * w.Ex
    EA = 2.0 * math.pi * r * w.Ex
    mu = 2.0 * math.pi * r * w.rho_area + nonstructural_mass / L

    lam1 = BEAM_LAMBDA1.get(bc, BEAM_LAMBDA1["cantilever"])
    f_lat = (lam1 ** 2 / (2.0 * math.pi)) * math.sqrt(EI / (mu * L ** 4))
    f_ax = (1.0 / (4.0 * L)) * math.sqrt(EA / mu)   # fixed-free rod, mode 1
    return f_lat, f_ax
