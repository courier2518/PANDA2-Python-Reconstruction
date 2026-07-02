"""
loads.py -- Launch-condition loads --> shell membrane line loads
=================================================================

PANDA2 accepts panel loads as up to five combinations of in-plane stress
resultants Nx, Ny, Nxy plus normal pressure p, split into "Load Set A"
(eigenvalue loads, multiplied by the buckling load factor) and "Load Set B"
(fixed loads, NOT multiplied) -- PANDA2 paper Eq. (1.1):

    N_crit = N(Load Set B) + (buckling load factor) * N(Load Set A)

We keep that exact structure.  This module additionally provides a
launch-vehicle preprocessor that converts vehicle-level design conditions --
quasi-static axial and lateral load factors (G's), supported mass, internal
or external pressure -- into the line loads a cylindrical vessel wall sees.
This preprocessor is NOT part of PANDA2 or SP-8007; it is standard
launch-loads bookkeeping added for the Senior Design use case (assumptions
documented in the README):

  Axial line load from inertia (thrust) loading:
      P_axial = n_ax * g * M_supported  (+ any direct applied axial force)
      Nx_axial = P_axial / (2 pi r)                     [uniform]

  Bending from lateral acceleration: the lateral inertia of the supported
  mass acting at a moment arm z_cg above the analyzed station produces
      M_bend = n_lat * g * M_supported * z_cg  (+ any direct applied moment)
  and a peak axial line load (beam bending of a thin ring cross section,
  I = pi r^3 t, c = r):
      Nx_bend = M_bend / (pi r^2)                        [peak, one side]

  Pressure loads (thin-shell membrane):
      hoop:  Ny = p r      axial: Nx_p = p r / 2   (closed ends /
                                                     hydrostatic head ignored:
                                                     ASSUMPTION)
  Internal pressure (p > 0 internal) RELIEVES axial compression and puts the
  hoop direction in tension (stabilizing, handled by Delta-gamma and by
  reducing net compression); external pressure destabilizes and is checked
  against p_cr directly.

Sign conventions OUT of this module (buckling convention):
  Nx, Ny  : positive in COMPRESSION
  p_ext   : positive external (destabilizing) pressure
  p_int   : positive internal pressure
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

G_SI = 9.80665      # m/s^2
G_US = 386.088      # in/s^2  (PANDA2's example units are lb/in; support both)


@dataclass
class LaunchCondition:
    """One design load case (analogous to one PANDA2 'load set').

    Direct-entry line loads (Nx_a, Ny_a, Nxy_a / *_b) let the user bypass
    the launch preprocessor entirely and drive the code exactly like PANDA2's
    MAINSETUP processor (Load Set A = eigenvalue loads, Load Set B = fixed).
    """
    name: str = "case"
    # --- launch-vehicle level inputs (preprocessor path) ---
    axial_g: float = 0.0          # quasi-static axial load factor (n_ax)
    lateral_g: float = 0.0        # quasi-static lateral load factor (n_lat)
    supported_mass: float = 0.0   # mass carried through the analyzed station
    cg_offset: float = 0.0        # moment arm of that mass for lateral g
    axial_force: float = 0.0      # additional direct axial force (compression +)
    bending_moment: float = 0.0   # additional direct bending moment
    torque: float = 0.0           # applied torque (drives Nxy)
    p_internal: float = 0.0       # internal pressure (>0)
    p_external: float = 0.0       # external pressure (>0, destabilizing)
    g_value: float = G_SI         # gravitational constant in user's units
    # --- direct line-load entry (PANDA2-style), added to the above ---
    Nx_a: float = 0.0; Ny_a: float = 0.0; Nxy_a: float = 0.0   # Load Set A
    Nx_b: float = 0.0; Ny_b: float = 0.0; Nxy_b: float = 0.0   # Load Set B
    # --- factors of safety (PANDA2 asks for these in MAINSETUP:
    #     'Factor of safety for general instability, FSGEN(1)' etc.) ---
    fs_general: float = 1.4       # typical NASA ultimate FS (ASSUMPTION:
    fs_local: float = 1.4         #  NASA-STD-5001 ultimate 1.4; user-settable)
    fs_crippling: float = 1.4
    fs_stress: float = 1.4
    fs_pressure: float = 1.4

    def line_loads(self, r: float):
        """Resolve this condition into (Load Set A, Load Set B) line loads.

        Returns dict with:
          NxA, NyA, NxyA : eigenvalue loads (compression +)
          NxB, NyB, NxyB : fixed loads
          p_net_ext      : net destabilizing external pressure (>0 if ext)
          p_int          : internal pressure (for Delta-gamma stabilization)

        ASSUMPTION (conservative, stated): all inertia/bending/torque loads
        are placed in Load Set A (scaled by the eigenvalue), while pressure-
        induced membrane loads go to Load Set B (pressure is usually a
        controlled, well-known quantity while inertia loads carry the
        uncertainty).  This mirrors the PANDA2 tutorial's treatment where
        pressure-caused resultants appear as Nxo(p), Nyo(p) additions to
        Load Set B (paper Sec. 6.2 load definitions).
        """
        g = self.g_value
        # axial compression from axial inertia + direct force
        P = self.axial_g * g * self.supported_mass + self.axial_force
        Nx_axial = P / (2.0 * math.pi * r)
        # peak bending line load from lateral inertia + direct moment
        M = (self.lateral_g * g * self.supported_mass * self.cg_offset
             + self.bending_moment)
        Nx_bend = M / (math.pi * r ** 2)
        # shear flow from torque:  Nxy = T / (2 pi r^2)  (Bredt thin tube)
        Nxy_T = self.torque / (2.0 * math.pi * r ** 2)

        # pressure membrane loads (compression positive convention:
        # internal pressure -> axial TENSION -> negative Nx contribution)
        p_net = self.p_internal - self.p_external
        Nx_p = -p_net * r / 2.0          # closed-end axial (tension if p_int)
        Ny_p = -p_net * r                # hoop (tension if internal)

        return dict(
            NxA=self.Nx_a + Nx_axial + Nx_bend,
            NyA=self.Ny_a,
            NxyA=self.Nxy_a + Nxy_T,
            NxB=self.Nx_b + Nx_p,
            NyB=self.Ny_b + Ny_p,
            NxyB=self.Nxy_b,
            Nx_bend=Nx_bend,             # kept separate: bending uses its own
            Nx_axial_only=self.Nx_a + Nx_axial,  # gamma (SP-8007 Eq. 14 vs 9)
            p_ext=max(-p_net, 0.0),
            p_int=max(self.p_internal, 0.0),
            M_bend=M, P_axial=P, T=self.torque,
        )
