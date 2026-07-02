"""
panda2py -- an open-source, educational Python recreation of the analysis
core of David Bushnell's PANDA2 (minimum-weight design of stiffened panels
and shells), specialized to circular-cylindrical pressure vessels under
launch loads (axial/lateral g, torsion, pressure) and vibration.

Primary theory sources (both publicly available):

  [P2]  Bushnell, D., "PANDA2 -- Program for minimum weight design of
        stiffened, composite, locally buckled panels,"
        Computers & Structures, Vol. 25, No. 4, 1987.

  [SP]  NASA SP-8007-2020/REV 2, "Buckling of Thin-Walled Circular
        Cylinders," 2020.

PANDA2's closed-form ("PANDA-type", Model Type 1) buckling formulas live in
a 1983 reference we do not have; where needed, the mathematically equivalent
smeared-stiffener Donnell-theory formulas of SP-8007 (Eqs. 52-70) are used
instead, with SP-8007's recommended knockdown (correlation) factors.

See README.md for the full list of assumptions, scope exclusions, and
equation-by-equation citations.
"""

__version__ = "0.1.0"

# Re-export the user-facing API so that
#   from panda2py import Laminate, Structure, ...
# works without knowing the module layout.
from .materials import Lamina, Ply, Laminate
from .smeared import Stiffener, SmearedWall, smear
from .loads import LaunchCondition, G_SI, G_US
from .analysis import Structure, Margin, analyze, vibration_check
from . import buckling, knockdown, vibration

__all__ = [
    "Lamina", "Ply", "Laminate",
    "Stiffener", "SmearedWall", "smear",
    "LaunchCondition", "G_SI", "G_US",
    "Structure", "Margin", "analyze", "vibration_check",
    "buckling", "knockdown", "vibration",
]
