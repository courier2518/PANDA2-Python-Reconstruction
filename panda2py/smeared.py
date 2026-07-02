"""
smeared.py -- Smeared-stiffener elastic constants for stiffened cylinders
==========================================================================

Implements the eleven orthotropic-shell stiffness coefficients of
NASA SP-8007 (2020 Rev 2), Section 4.1.2.6.1, Eqs. (71)-(81):

    Ex_b, Ey_b, Exy_b, Gxy_b   -- extensional (membrane) stiffnesses
    Dx_b, Dy_b, Dxy_b          -- bending/twisting stiffnesses
    Cx_b, Cy_b, Cxy_b, Kxy_b   -- bending-extension coupling stiffnesses
                                  (nonzero when stiffeners are eccentric or
                                  the laminate is unsymmetric)

The "_b" suffix denotes SP-8007's overbar.  These feed the Aij determinant
buckling equations (SP-8007 Eqs. 52-59 and 64-65) implemented in buckling.py.

This "smearing" of discrete stringers/rings into an equivalent orthotropic
layer is exactly the Model-Type-1 idealization used by Bushnell's PANDA and
by PANDA2's closed-form branch ("A smeared stiffener model, based on the
closed form theory used in PANDA [1]" -- PANDA2 paper Sec. 19.6), so this
module is the mathematical bridge between the two source documents.

Stiffener cross sections supported: rectangular blade, T, J (angle), hat,
and I -- the same menu PANDA2's BEGIN processor offers (paper Sec. 3.2:
"T, J, R, A(hat), I").  For each we compute area A, centroid offset z_bar,
moment of inertia about the SKIN REFERENCE SURFACE I_ref (SP-8007: "The
moments of inertia of the ring and stringer stiffeners are calculated
relative to the reference-surface of the skin"), and St. Venant torsion
constant J (thin-wall strip formula sum(b*t^3)/3 -- standard for open thin
sections; ASSUMPTION for the closed hat cell, where we conservatively treat
the hat as an open section unless the user overrides J).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math

from .materials import Laminate


# ----------------------------------------------------------------------------
# Stiffener cross-section property calculator
# ----------------------------------------------------------------------------
@dataclass
class Stiffener:
    """A discrete stiffener (stringer or ring) of isotropic material.

    ASSUMPTION: stiffeners are treated as isotropic beams smeared per
    SP-8007 Eq. 71-81, which were written for "multilayered cylinders with
    ISOTROPIC rings and stringers" (SP-8007 Sec. 4.1.2.6.1).  PANDA2 proper
    allows laminated stiffener segments; supporting that here would require
    the discretized-module (BOSOR4-type) branch which is out of scope for
    this educational port (see README, 'Scope').

    Geometry parameters (see ASCII sketches in README):
        shape   : 'blade' | 'T' | 'J' | 'hat' | 'I'
        h_web   : web height (measured from skin outer surface)
        t_web   : web thickness
        w_flange, t_flange : outstanding flange width / thickness
                             (unused for 'blade')
        w_base, t_base     : faying (attached) flange width / thickness
                             (hat crown width for 'hat'); 0 if none
        external: True if the stiffener is on the OUTSIDE of the cylinder
                  (z positive outward, SP-8007 Fig. 4-7). External vs
                  internal placement flips the sign of the eccentricity,
                  which strongly affects buckling (SP-8007 Sec. 4.1.2:
                  "the eccentricity effect is very pronounced for axially
                  stiffened cylinders in compression").
    """
    E: float                 # Young's modulus of stiffener material
    G: float                 # shear modulus of stiffener material
    rho: float               # density (for weight/vibration)
    spacing: float           # b_s (stringers) or b_r (rings)
    shape: str = "blade"
    h_web: float = 0.0
    t_web: float = 0.0
    w_flange: float = 0.0
    t_flange: float = 0.0
    w_base: float = 0.0
    t_base: float = 0.0
    external: bool = True
    J_override: Optional[float] = None   # user-supplied torsion constant
    Fcy: float = math.inf    # compressive yield/allowable for crippling checks

    # -------------------------------------------------------------- segments
    def _segments(self, t_skin: float):
        """Return [(area, z_centroid, I_own, width, thick)] for each plate
        element of the section.  z is measured from the SKIN REFERENCE
        SURFACE (mid-surface of skin), positive outward; the skin outer
        surface is therefore at z = +t_skin/2 for external stiffeners and
        the inner surface at z = -t_skin/2 for internal ones.
        """
        s = 1.0 if self.external else -1.0     # sign of outward direction
        z0 = s * t_skin / 2.0                  # surface the stiffener sits on
        segs = []

        def add(width, thick, z_c, vertical):
            area = width * thick
            # own-axis inertia of a rectangle about its centroid, bending
            # about the circumferential (for stringers) axis:
            if vertical:                        # web-like: 'width' is height
                I_own = thick * width ** 3 / 12.0
            else:                               # flange-like: bends about
                I_own = width * thick ** 3 / 12.0   # its weak axis
            segs.append((area, z_c, I_own, width, thick))

        if self.w_base > 0 and self.t_base > 0 and self.shape != "hat":
            # faying flange sitting on the skin
            add(self.w_base, self.t_base, z0 + s * self.t_base / 2.0, False)
            z0 = z0 + s * self.t_base           # web starts atop the base

        if self.shape == "blade":
            add(self.h_web, self.t_web, z0 + s * self.h_web / 2.0, True)

        elif self.shape in ("T", "J"):
            add(self.h_web, self.t_web, z0 + s * self.h_web / 2.0, True)
            # outstanding flange at web tip ('J' = one-sided, 'T' = symmetric;
            # identical smeared properties -- difference matters only for
            # rolling instability, which we flag, not compute; see README)
            add(self.w_flange, self.t_flange,
                z0 + s * (self.h_web + self.t_flange / 2.0), False)

        elif self.shape == "I":
            add(self.h_web, self.t_web, z0 + s * self.h_web / 2.0, True)
            add(self.w_flange, self.t_flange,
                z0 + s * (self.h_web + self.t_flange / 2.0), False)
            # (base flange already added above via w_base/t_base)

        elif self.shape == "hat":
            # trapezoidal hat: two inclined webs + crown of width w_base.
            # ASSUMPTION: webs treated as vertical of height h_web for the
            # smeared properties (inclination affects local modes computed
            # by PANDA2's discretized module, which is out of scope).
            for _ in range(2):
                add(self.h_web, self.t_web, z0 + s * self.h_web / 2.0, True)
            add(self.w_base, self.t_base,
                z0 + s * (self.h_web + self.t_base / 2.0), False)
        else:
            raise ValueError(f"unknown stiffener shape '{self.shape}'")
        return segs

    # ---------------------------------------------------------- section props
    def section_properties(self, t_skin: float):
        """Return (A, z_bar, I_ref, J).

        A     : cross-sectional area of one stiffener
        z_bar : centroid offset from skin reference surface (signed;
                SP-8007's z~_s or z~_r, Fig. 4-7)
        I_ref : second moment of area about the skin reference surface
                (this is the 'I' + 'A z^2' combination SP-8007 Eq. 75/76
                wants: it specifies I taken "relative to the reference
                surface of the skin", i.e. I_ref = I_centroid + A z_bar^2)
        J     : St. Venant torsion constant, thin-wall open-section formula
                J = sum(b_i t_i^3)/3 (Timoshenko), unless overridden.
        """
        segs = self._segments(t_skin)
        A = sum(a for a, *_ in segs)
        z_bar = sum(a * z for a, z, *_ in segs) / A
        I_ref = sum(I + a * z * z for a, z, I, *_ in segs)
        if self.J_override is not None:
            J = self.J_override
        else:
            J = sum(w * t ** 3 for *_, w, t in segs) / 3.0
        return A, z_bar, I_ref, J


# ----------------------------------------------------------------------------
# Smeared orthotropic-shell constants (SP-8007 Eqs. 71-81)
# ----------------------------------------------------------------------------
@dataclass
class SmearedWall:
    """Container for the eleven SP-8007 smeared stiffnesses + mass data."""
    Ex: float; Ey: float; Exy: float; Gxy: float
    Dx: float; Dy: float; Dxy: float
    Cx: float; Cy: float; Cxy: float; Kxy: float
    rho_area: float          # smeared mass per unit shell area
    t_skin: float            # skin thickness (for reporting)


def smear(skin: Laminate,
          stringers: Optional[Stiffener] = None,
          rings: Optional[Stiffener] = None) -> SmearedWall:
    """Assemble SP-8007 Eqs. (71)-(81) smeared constants.

    The skin contribution is taken from the laminate ABD matrices, which is
    the exact multilayer sum SP-8007 writes as sum over k of
    (E/(1-nu_x nu_y))_k t_k (...) terms:

        A11 = Ex_b(skin part),  A22 = Ey_b(skin),  A12 = Exy_b(skin),
        A66 = Gxy_b(skin);  B11 = Cx_b(skin), B22 = Cy_b(skin),
        B12 = Cxy_b(skin), B66 = Kxy_b(skin);  D11 = Dx_b(skin),
        D22 = Dy_b(skin);  and per Eq. 77 the twisting stiffness is
        Dxy_b(skin) = D12 + 2*D66 + 2*D66 ... -- careful:

    NOTE on Dxy: SP-8007 Eq. 77 defines
        Dxy_b = sum_k (4 Gxy + nu_x Ey/(1-..) + nu_y Ex/(1-..))_k (t^3/12 + ..)
              + Gs Js / bs + Gr Jr / br
    In CLT terms the bracket equals (D12 + 2*D66) + (D12 + 2*D66) applied to
    the twist operator; the buckling operator A33 (Eq. 56) uses Dxy_b as the
    coefficient of (m pi/L)^2 (n/r)^2, so the CLT-consistent identification is
        Dxy_b(skin) = 2*D12 ... let us be precise:
    Donnell operator: D11 w,xxxx + 2(D12+2D66) w,xxyy + D22 w,yyyy.
    SP-8007 Eq. 56:   Dx (m pi/L)^4 + Dxy (mpi/L)^2 (n/r)^2 + Dy (n/r)^4.
    Comparing:  Dxy_b == 2*(D12 + 2*D66)  <- factor of 2 lives inside Dxy_b.
    Check vs Eq. 77 isotropic reduction (Eq. 91 family):
        (4G + nuE/(1-nu^2) + nuE/(1-nu^2)) t^3/12
        = t^3/12 * (4*E/(2(1+nu)) + 2 nu E/(1-nu^2))
        = t^3/12 * (2E(1-nu)/(1-nu^2) + 2 nu E /(1-nu^2))
        = 2 E t^3 / (12 (1-nu^2)) = 2*D  == 2*(D12 + 2 D66) for isotropic. OK.
    """
    A, B, D = skin.abd()

    # ---- skin (multilayer) part; SP-8007 sum-over-k terms == ABD entries
    Ex = A[0, 0]; Ey = A[1, 1]; Exy = A[0, 1]; Gxy = A[2, 2]
    Cx = B[0, 0]; Cy = B[1, 1]; Cxy = B[0, 1]; Kxy = B[2, 2]
    Dx = D[0, 0]; Dy = D[1, 1]
    Dxy = 2.0 * (D[0, 1] + 2.0 * D[2, 2])       # see docstring derivation

    rho_area = skin.areal_density
    t_skin = skin.thickness

    # ---- stringer (axial stiffener) part: SP-8007 Eqs. 71, 75, 77, 78
    if stringers is not None:
        As, zs, Is_ref, Js = stringers.section_properties(t_skin)
        bs = stringers.spacing
        Ex += stringers.E * As / bs                       # Eq. 71
        Dx += stringers.E * Is_ref / bs                   # Eq. 75 (I about ref
        #                                                   surface = I + A z^2)
        Cx += zs * stringers.E * As / bs                  # Eq. 78
        Dxy += stringers.G * Js / bs                      # Eq. 77
        rho_area += stringers.rho * As / bs

    # ---- ring (circumferential stiffener) part: Eqs. 72, 76, 77, 79
    if rings is not None:
        Ar, zr, Ir_ref, Jr = rings.section_properties(t_skin)
        br = rings.spacing
        Ey += rings.E * Ar / br                           # Eq. 72
        Dy += rings.E * Ir_ref / br                       # Eq. 76
        Cy += zr * rings.E * Ar / br                      # Eq. 79
        Dxy += rings.G * Jr / br                          # Eq. 77
        rho_area += rings.rho * Ar / br

    return SmearedWall(Ex=Ex, Ey=Ey, Exy=Exy, Gxy=Gxy,
                       Dx=Dx, Dy=Dy, Dxy=Dxy,
                       Cx=Cx, Cy=Cy, Cxy=Cxy, Kxy=Kxy,
                       rho_area=rho_area, t_skin=t_skin)
