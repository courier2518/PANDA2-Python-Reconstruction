"""
materials.py -- Lamina / laminate constitutive models (Classical Lamination Theory)
====================================================================================

PANDA2 heritage
---------------
PANDA2's first computational step for every panel segment is the assembly of the
6x6 integrated constitutive matrix C(i,j) relating the in-plane stress resultants
(Nx, Ny, Nxy) and moment resultants (Mx, My, Mxy) to the reference-surface strains
(ex, ey, exy) and curvature changes (kx, ky, kxy):

    { N }   [ A  B ] { e }
    {   } = [      ] {   }        (PANDA2 paper, Sec. 8.1, "Calculation of C(i,j)")
    { M }   [ B  D ] { k }

Bushnell calls this matrix C(i,j); in standard laminate mechanics it is the
[A B; B D] "ABD" matrix of Classical Lamination Theory (CLT).  The mapping is:

    C11..C33  <->  A11, A12, A16 / A12, A22, A26 / A16, A26, A66
    C14..C36  <->  B-matrix (bending-extension coupling)
    C44..C66  <->  D11, D12, D16 / D12, D22, D26 / D16, D26, D66

(Bushnell explicitly notes in Sec. 19.5 of the PANDA2 paper that his C44, C45,
C55, C66 are the plate bending stiffnesses D11, D12, D22, D66.)

PANDA2 also computes the effective transverse-shear stiffness of the layered
wall (paper Eq. 8.4):

    G_eff = T_eff / sum_i( t_i / G13_i )

which feeds the transverse-shear-deformation knockdown factor of Eq. 8.3.
That series ("springs in series") formula is implemented here as
`Laminate.transverse_shear_stiffness`.

Sign/geometry conventions
-------------------------
z is measured from the laminate reference surface (mid-surface by default),
positive OUTWARD (radially outward for a cylinder), matching NASA SP-8007
(2020 Rev 2) Figure 4-6 ("positive valued for layers radially outside of the
reference surface").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import math

import numpy as np


# ----------------------------------------------------------------------------
# Orthotropic lamina (a single ply) -- also used degenerately for isotropic
# sheet by setting E1 = E2 = E, G12 = E/2(1+nu).
# ----------------------------------------------------------------------------
@dataclass
class Lamina:
    """Single orthotropic ply, properties in the MATERIAL (1-2) axes.

    Units are whatever consistent system the user chooses (PANDA2 was famously
    unit-agnostic; the examples in Bushnell's paper are lb/in/psi).

    Attributes
    ----------
    E1, E2   : Young's moduli along / transverse to the fiber.
    G12      : In-plane shear modulus.
    nu12     : Major Poisson ratio (nu21 = nu12 * E2 / E1 by reciprocity).
    G13, G23 : Transverse shear moduli (used only for the transverse-shear
               knockdown of PANDA2 Eq. 8.3/8.4).  Default: G13 = G12,
               G23 = 0.5*G12 -- a common engineering assumption when the
               user has no measured data (ASSUMPTION, stated in README).
    rho      : Mass density (needed for weight and vibration).
    Allowables (max-stress criterion, the same constraint set PANDA2 uses:
    "maximum tensile or compressive stress along the fibers and normal to the
    fibers in each lamina, and maximum in-plane shear stress in each lamina"
    -- PANDA2 abstract):
    F1t, F1c : fiber-direction tension / compression allowables (+, + values)
    F2t, F2c : transverse tension / compression allowables
    F12s     : in-plane shear allowable
    """

    E1: float
    E2: float
    G12: float
    nu12: float
    rho: float = 0.0
    G13: Optional[float] = None
    G23: Optional[float] = None
    F1t: float = math.inf
    F1c: float = math.inf
    F2t: float = math.inf
    F2c: float = math.inf
    F12s: float = math.inf
    name: str = "lamina"

    def __post_init__(self):
        # Default transverse shear moduli if the user did not supply them.
        if self.G13 is None:
            self.G13 = self.G12
        if self.G23 is None:
            self.G23 = 0.5 * self.G12

    # Reduced (plane-stress) stiffness matrix Q in material axes.
    def Q(self) -> np.ndarray:
        nu21 = self.nu12 * self.E2 / self.E1        # Poisson reciprocity
        denom = 1.0 - self.nu12 * nu21
        Q11 = self.E1 / denom
        Q22 = self.E2 / denom
        Q12 = self.nu12 * self.E2 / denom
        Q66 = self.G12
        return np.array([[Q11, Q12, 0.0],
                         [Q12, Q22, 0.0],
                         [0.0, 0.0, Q66]])

    @staticmethod
    def isotropic(E: float, nu: float, rho: float = 0.0,
                  Fty: float = math.inf, Fcy: float = math.inf,
                  Fsu: float = math.inf, name: str = "isotropic") -> "Lamina":
        """Convenience constructor for an isotropic sheet treated as a lamina."""
        G = E / (2.0 * (1.0 + nu))
        return Lamina(E1=E, E2=E, G12=G, nu12=nu, rho=rho,
                      F1t=Fty, F1c=Fcy, F2t=Fty, F2c=Fcy, F12s=Fsu,
                      name=name)


def _Qbar(lam: Lamina, theta_deg: float) -> np.ndarray:
    """Transform lamina stiffness Q from material axes to laminate (x-y) axes.

    Standard CLT transformation (see e.g. Jones, 'Mechanics of Composite
    Materials'); PANDA2 performs the equivalent operation when it assembles
    C(i,j) for each segment wall.
    """
    Q = lam.Q()
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    # Transformation matrix for stress (engineering shear strain convention)
    T = np.array([[c * c, s * s, 2 * s * c],
                  [s * s, c * c, -2 * s * c],
                  [-s * c, s * c, c * c - s * s]])
    # Reuter matrix accounts for engineering vs tensor shear strain
    R = np.diag([1.0, 1.0, 2.0])
    Tinv = np.linalg.inv(T)
    return Tinv @ Q @ R @ T @ np.linalg.inv(R)


@dataclass
class Ply:
    """One layer in a stack: a material, a fiber angle, and a thickness."""
    material: Lamina
    angle_deg: float
    thickness: float


@dataclass
class Laminate:
    """A stack of plies; computes the CLT A, B, D matrices (PANDA2's C(i,j)).

    The reference surface is the geometric mid-surface of the stack unless
    `z_ref_offset` shifts it (positive offset moves the reference surface
    outward).  PANDA2 uses each segment's wall middle surface as reference
    (paper Sec. 8.1), which is the default here.
    """
    plies: List[Ply] = field(default_factory=list)
    z_ref_offset: float = 0.0

    # ---------------------------------------------------------------- basics
    @property
    def thickness(self) -> float:
        return sum(p.thickness for p in self.plies)

    @property
    def areal_density(self) -> float:
        """Mass per unit area of the wall (for weight and vibration)."""
        return sum(p.material.rho * p.thickness for p in self.plies)

    def z_interfaces(self) -> np.ndarray:
        """z-coordinates of ply interfaces measured from the reference surface."""
        t = self.thickness
        z = [-t / 2.0 - self.z_ref_offset]
        for p in self.plies:
            z.append(z[-1] + p.thickness)
        return np.array(z)

    # ------------------------------------------------------------ ABD matrix
    def abd(self):
        """Return (A, B, D) 3x3 matrices == PANDA2's 6x6 C(i,j) partitions.

        A_ij = sum Qbar_ij (z_k - z_{k-1})            [extensional]
        B_ij = 1/2 sum Qbar_ij (z_k^2 - z_{k-1}^2)    [coupling]
        D_ij = 1/3 sum Qbar_ij (z_k^3 - z_{k-1}^3)    [bending]
        """
        A = np.zeros((3, 3))
        B = np.zeros((3, 3))
        D = np.zeros((3, 3))
        z = self.z_interfaces()
        for k, p in enumerate(self.plies):
            Qb = _Qbar(p.material, p.angle_deg)
            z0, z1 = z[k], z[k + 1]
            A += Qb * (z1 - z0)
            B += Qb * (z1 ** 2 - z0 ** 2) / 2.0
            D += Qb * (z1 ** 3 - z0 ** 3) / 3.0
        return A, B, D

    # -------------------------------------------- transverse shear stiffness
    def transverse_shear_stiffness(self) -> float:
        """Effective transverse shear modulus G_eff of the layered wall.

        PANDA2 paper Eq. (8.4):
            G_eff = T_eff / sum_i [ t(i) / G13(i) ]
        i.e., the layers act as shear springs in series through the thickness.
        Returned as a modulus; multiply by thickness for a shear stiffness
        per unit width (t*G_eff) as used in the Timoshenko knockdown Eq. (8.3).
        """
        t_over_g = sum(p.thickness / p.material.G13 for p in self.plies)
        return self.thickness / t_over_g

    # ----------------------------------------------------- equivalent smears
    def equivalent_engineering_constants(self):
        """Membrane-equivalent Ex, Ey, Gxy, nu_xy of the laminate.

        Derived from the inverse of the A matrix (standard CLT result);
        used for quick isotropic-equivalent checks and reporting only.
        """
        A, _, _ = self.abd()
        a = np.linalg.inv(A)
        t = self.thickness
        Ex = 1.0 / (a[0, 0] * t)
        Ey = 1.0 / (a[1, 1] * t)
        Gxy = 1.0 / (a[2, 2] * t)
        nuxy = -a[0, 1] / a[0, 0]
        return Ex, Ey, Gxy, nuxy

    # ------------------------------------------------------- stress recovery
    def ply_stresses(self, eps0: np.ndarray, kappa: np.ndarray):
        """Recover material-axis stresses at each ply mid-plane.

        eps0  : reference-surface strains  [ex, ey, gxy]
        kappa : curvature changes          [kx, ky, kxy]

        Returns list of (ply, sigma1, sigma2, tau12).  This supports the
        PANDA2 stress constraints (max fiber / transverse / shear stress per
        lamina).  Mid-ply evaluation is an ASSUMPTION (PANDA2 evaluates at
        extreme fibers of critical segments); adequate for an educational
        margin check and slightly unconservative for very thick plies.
        """
        out = []
        z = self.z_interfaces()
        for k, p in enumerate(self.plies):
            zm = 0.5 * (z[k] + z[k + 1])              # ply mid-plane z
            eps_xy = eps0 + zm * kappa                 # total strain at zm
            Qb = _Qbar(p.material, p.angle_deg)
            sig_xy = Qb @ eps_xy                       # stresses in x-y axes
            # rotate stresses into material (1-2) axes
            th = math.radians(p.angle_deg)
            c, s = math.cos(th), math.sin(th)
            T = np.array([[c * c, s * s, 2 * s * c],
                          [s * s, c * c, -2 * s * c],
                          [-s * c, s * c, c * c - s * s]])
            sig_12 = T @ sig_xy
            out.append((p, sig_12[0], sig_12[1], sig_12[2]))
        return out
