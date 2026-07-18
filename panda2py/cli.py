"""
cli.py -- Command-line interface for panda2py
==============================================

PANDA2 was organized as a chain of interactive processors:
    BEGIN -> DECIDE -> MAINSETUP -> PANDAOPT / PANDAOPT ...
(paper Sec. 2.1 "Sample runstream").  BEGIN collected geometry/material,
DECIDE chose decision (design) variables, MAINSETUP collected loads and
factors of safety, PANDAOPT ran analysis/optimization.

This open educational port replaces the interactive prompts with a single
'--'-flag CLI (per project requirement).  Because a stiffened composite
vessel has too many parameters for flags alone, the full definition lives
in a JSON input file (--input) that mirrors BEGIN/MAINSETUP; the most
common scalar quantities can be overridden by flags.  Run

    python -m panda2py --write-example example.json

to generate a documented template, then

    python -m panda2py --input example.json                 (analysis)
    python -m panda2py --input example.json --optimize      (min weight)
    python -m panda2py --input example.json --no-vibration  (skip modes)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import List

from .materials import Lamina, Ply, Laminate
from .smeared import Stiffener
from .loads import LaunchCondition, G_SI, G_US
from .analysis import Structure, analyze, vibration_check, Margin


# =============================================================================
# JSON input handling (the BEGIN / MAINSETUP replacement)
# =============================================================================
EXAMPLE = {
    "_comment": [
        "panda2py input file. Any consistent unit system (SI shown: m, N, Pa, kg).",
        "Set units='us' for lb/in/psi (changes only the g constant).",
        "This example: ring+stringer-stiffened aluminum LOX tank barrel,",
        "loosely in the spirit of the ARIANE 4 interstage example of the",
        "PANDA2 paper (Sec. 22), scaled to round numbers."
    ],
    "units": "si",
    "geometry": {"radius": 1.5, "length": 4.0, "boundary": "cantilever",
                 "nonstructural_mass": 2500.0},
    "materials": {
        "al2219": {"type": "isotropic", "E": 73.0e9, "nu": 0.33,
                   "rho": 2840.0, "Fty": 350.0e6, "Fcy": 350.0e6,
                   "Fsu": 210.0e6}
    },
    "skin": {"_comment": "list of plies bottom-to-top: [material, angle_deg, thickness]",
             "plies": [["al2219", 0.0, 0.004]]},
    "stringers": {"material": "al2219", "shape": "T", "spacing": 0.15,
                  "h_web": 0.040, "t_web": 0.004,
                  "w_flange": 0.030, "t_flange": 0.004,
                  "w_base": 0.0, "t_base": 0.0, "external": False},
    "rings": {"material": "al2219", "shape": "T", "spacing": 0.50,
              "h_web": 0.060, "t_web": 0.005,
              "w_flange": 0.040, "t_flange": 0.005,
              "w_base": 0.0, "t_base": 0.0, "external": False},
    "load_cases": [
        {"name": "max-Q compression + internal pressure",
         "axial_g": 6.0, "lateral_g": 2.0,
         "supported_mass": 12000.0, "cg_offset": 3.0,
         "p_internal": 250000.0, "p_external": 0.0, "torque": 0.0,
         "fs_general": 1.4, "fs_local": 1.4, "fs_crippling": 1.4,
         "fs_stress": 1.4, "fs_pressure": 2.0},
        {"name": "pre-press ground wind (external vacuum check)",
         "axial_g": 1.0, "lateral_g": 0.5,
         "supported_mass": 12000.0, "cg_offset": 3.0,
         "p_internal": 0.0, "p_external": 101325.0}
    ],
    "vibration": {"min_lateral_hz": 10.0, "min_axial_hz": 25.0}
}


def load_input(path: str):
    with open(path) as f:
        cfg = json.load(f)

    g_val = G_US if cfg.get("units", "si").lower() == "us" else G_SI

    # ---- materials
    mats = {}
    for name, m in cfg["materials"].items():
        if m.get("type", "isotropic") == "isotropic":
            mats[name] = Lamina.isotropic(
                E=m["E"], nu=m["nu"], rho=m.get("rho", 0.0),
                Fty=m.get("Fty", math.inf), Fcy=m.get("Fcy", math.inf),
                Fsu=m.get("Fsu", math.inf), name=name)
        else:  # orthotropic lamina (composite ply)
            mats[name] = Lamina(
                E1=m["E1"], E2=m["E2"], G12=m["G12"], nu12=m["nu12"],
                rho=m.get("rho", 0.0), G13=m.get("G13"), G23=m.get("G23"),
                F1t=m.get("F1t", math.inf), F1c=m.get("F1c", math.inf),
                F2t=m.get("F2t", math.inf), F2c=m.get("F2c", math.inf),
                F12s=m.get("F12s", math.inf), name=name)

    # ---- skin laminate
    plies = [Ply(mats[p[0]], float(p[1]), float(p[2]))
             for p in cfg["skin"]["plies"]]
    skin = Laminate(plies)

    # ---- stiffeners
    def make_stiff(key):
        s = cfg.get(key)
        if not s:
            return None
        m = mats[s["material"]]
        G = m.E1 / (2.0 * (1.0 + m.nu12))
        return Stiffener(E=m.E1, G=G, rho=m.rho, Fcy=m.F1c,
                         spacing=s["spacing"], shape=s.get("shape", "blade"),
                         h_web=s.get("h_web", 0.0), t_web=s.get("t_web", 0.0),
                         w_flange=s.get("w_flange", 0.0),
                         t_flange=s.get("t_flange", 0.0),
                         w_base=s.get("w_base", 0.0),
                         t_base=s.get("t_base", 0.0),
                         external=s.get("external", True),
                         J_override=s.get("J"))

    geo = cfg["geometry"]
    struct = Structure(radius=geo["radius"], length=geo["length"],
                       skin=skin,
                       stringers=make_stiff("stringers"),
                       rings=make_stiff("rings"),
                       boundary=geo.get("boundary", "cantilever"),
                       nonstructural_mass=geo.get("nonstructural_mass", 0.0))

    cases = []
    for c in cfg.get("load_cases", []):
        cases.append(LaunchCondition(
            name=c.get("name", "case"),
            axial_g=c.get("axial_g", 0.0), lateral_g=c.get("lateral_g", 0.0),
            supported_mass=c.get("supported_mass", 0.0),
            cg_offset=c.get("cg_offset", 0.0),
            axial_force=c.get("axial_force", 0.0),
            bending_moment=c.get("bending_moment", 0.0),
            torque=c.get("torque", 0.0),
            p_internal=c.get("p_internal", 0.0),
            p_external=c.get("p_external", 0.0),
            g_value=g_val,
            Nx_a=c.get("Nx_a", 0.0), Ny_a=c.get("Ny_a", 0.0),
            Nxy_a=c.get("Nxy_a", 0.0),
            Nx_b=c.get("Nx_b", 0.0), Ny_b=c.get("Ny_b", 0.0),
            Nxy_b=c.get("Nxy_b", 0.0),
            fs_general=c.get("fs_general", 1.4),
            fs_local=c.get("fs_local", 1.4),
            fs_crippling=c.get("fs_crippling", 1.4),
            fs_stress=c.get("fs_stress", 1.4),
            fs_pressure=c.get("fs_pressure", 1.4)))

    vibr = cfg.get("vibration", {})
    return struct, cases, vibr, cfg


# =============================================================================
# report printing (PANDA2-style margin tables)
# =============================================================================
def print_margins(margins: List[Margin]):
    print(f"    {'MARGIN':>10s}   CONSTRAINT")
    for i, m in enumerate(sorted(margins, key=lambda x: x.value), 1):
        flag = "  " if m.ok else "**"
        print(f" {flag}{i:2d} {m.value:10.3E}   {m.label}")
    worst = min(margins, key=lambda x: x.value)
    status = "ALL MARGINS POSITIVE" if worst.ok else \
             "DESIGN FAILS (negative margins flagged **)"
    print(f"    ---> {status}; most critical: {worst.label} "
          f"(MS = {worst.value:+.3f})")


def run_analysis(struct, cases, vibr, args) -> float:
    """Full run; returns the worst margin over everything (for optimizer)."""
    worst = math.inf
    case_margin_sets = []
    print("=" * 78)
    print(" panda2py -- PANDA2-inspired stiffened-shell buckling analysis")
    print("  (educational port; theory: Bushnell C&S 25(4) 1987 + "
          "NASA SP-8007 2020 Rev 2)")
    print("=" * 78)
    print(f" geometry: r = {struct.radius:g}, L = {struct.length:g}, "
          f"skin t = {struct.skin.thickness:g}")
    print(f" stiffening: stringers={'yes' if struct.stringers else 'no'}"
          f"{f' (b_s={struct.stringers.spacing:g})' if struct.stringers else ''},"
          f" rings={'yes' if struct.rings else 'no'}"
          f"{f' (b_r={struct.rings.spacing:g})' if struct.rings else ''}")
    print(f" structural mass = {struct.weight():.2f}")

    for case in cases:
        print("-" * 78)
        ll = case.line_loads(struct.radius)
        print(f" LOAD CASE: {case.name}")
        print(f"   P_axial = {ll['P_axial']:.4g}   M_bend = {ll['M_bend']:.4g}"
              f"   T = {ll['T']:.4g}")
        print(f"   Load Set A (eigenvalue): Nx = {ll['NxA']:.4g}  "
              f"Ny = {ll['NyA']:.4g}  Nxy = {ll['NxyA']:.4g}")
        print(f"   Load Set B (fixed):      Nx = {ll['NxB']:.4g}  "
              f"Ny = {ll['NyB']:.4g}  Nxy = {ll['NxyB']:.4g}")
        print(f"   p_int = {ll['p_int']:.4g}   p_ext = {ll['p_ext']:.4g}"
              f"   (compression-positive convention)")
        margins = analyze(struct, case,
                          use_pressure_stabilization=not args.no_pressure_stabilization,
                          verbose=not args.quiet,
                          use_module_fd=not args.no_module_fd)
        print_margins(margins)
        case_margin_sets.append((case.name, margins))
        worst = min(worst, min(m.value for m in margins))

    if not args.no_vibration:
        print("-" * 78)
        print(" VIBRATION / MINIMUM-FREQUENCY CHECK "
              "(extension -- not in PANDA2/SP-8007; see README)")
        vm, modes, f_lat, f_ax = vibration_check(
            struct,
            min_lat=args.min_lat_freq or vibr.get("min_lateral_hz", 10.0),
            min_ax=args.min_ax_freq or vibr.get("min_axial_hz", 25.0))
        print(f"   beam lateral f1 = {f_lat:.2f} Hz   "
              f"beam axial f1 = {f_ax:.2f} Hz")
        print("   lowest shell (breathing) modes:")
        for f, m, n in modes:
            print(f"      f = {f:9.2f} Hz   (m={m}, n={n})")
        print_margins(vm)
        worst = min(worst, min(m.value for m in vm))

    # ------------------------------------------------ optional Gruvbox plots
    if getattr(args, "plot", False):
        import os
        from . import plotting
        outdir = args.plot_dir
        os.makedirs(outdir, exist_ok=True)
        made = []
        # margin summary (all load cases, one figure)
        if case_margin_sets:
            made.append(plotting.plot_margins(
                case_margin_sets, os.path.join(outdir, "margins.png")))
        # discretized-module geometry + mode + lambda(m) curve
        cache = getattr(struct, "_module_cache", None)
        if cache not in (None, "n/a") and not args.no_module_fd:
            Ncr, m_c, lbl, model, mode, curve = cache
            made.append(plotting.plot_module(
                model, mode, m_c, curve, Ncr,
                os.path.join(outdir, "module_mode.png")))
        for p in made:
            print(f" wrote plot: {p}")
    return worst


# =============================================================================
# minimal optimizer -- honoring PANDA2's purpose ("minimum weight design")
# =============================================================================
def optimize(struct, cases, vibr, args):
    """Coordinate-descent minimum-weight sizing.

    PANDA2 uses the ADS optimizer (method of feasible directions) over
    user-chosen decision variables from its DECIDE processor.  This
    educational port uses a deliberately simple multiplicative coordinate
    search over: skin ply thicknesses, stringer (h_web, t_web), ring
    (h_web, t_web) -- enough to demonstrate the design loop without a
    nonlinear-programming dependency.  ASSUMPTION: spacings and shapes are
    fixed (PANDA2 can vary these too).
    """
    def set_scale(sk, ss, rs):
        for p, t0 in zip(struct.skin.plies, t0_plies):
            p.thickness = t0 * sk
        if struct.stringers:
            struct.stringers.h_web = s0[0] * ss
            struct.stringers.t_web = s0[1] * ss
            struct.stringers.w_flange = s0[2] * ss
            struct.stringers.t_flange = s0[3] * ss
        if struct.rings:
            struct.rings.h_web = r0[0] * rs
            struct.rings.t_web = r0[1] * rs
            struct.rings.w_flange = r0[2] * rs
            struct.rings.t_flange = r0[3] * rs
        # the discretized-module eigenvalue depends on every dimension just
        # changed -- invalidate its cache or the optimizer would size the
        # design against a stale module Ncr
        struct._module_cache = None

    def feasible_and_weight(sk, ss, rs):
        set_scale(sk, ss, rs)
        args_q = argparse.Namespace(**vars(args))
        args_q.quiet = True
        args_q.plot = False          # plots only for the final re-analysis
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            worst = run_analysis(struct, cases, vibr, args_q)
        return worst >= 0.0, struct.weight()

    t0_plies = [p.thickness for p in struct.skin.plies]
    s0 = ([struct.stringers.h_web, struct.stringers.t_web,
           struct.stringers.w_flange, struct.stringers.t_flange]
          if struct.stringers else [0, 0, 0, 0])
    r0 = ([struct.rings.h_web, struct.rings.t_web,
           struct.rings.w_flange, struct.rings.t_flange]
          if struct.rings else [0, 0, 0, 0])

    x = [1.0, 1.0, 1.0]                     # multipliers: skin, stringer, ring
    ok, wgt = feasible_and_weight(*x)
    # grow until feasible, then shrink each variable while staying feasible
    grow = 0
    while not ok and grow < 40:
        x = [xi * 1.10 for xi in x]
        ok, wgt = feasible_and_weight(*x)
        grow += 1
    if not ok:
        print(" optimizer: could not reach a feasible design by uniform "
              "growth; adjust the concept (spacings, shape, material).")
        return
    print(f" optimizer: feasible start at weight {wgt:.2f} "
          f"(scales skin/stringer/ring = {x[0]:.3f}/{x[1]:.3f}/{x[2]:.3f})")
    step = 0.05
    improved = True
    it = 0
    while improved and step > 0.005 and it < 200:
        improved = False
        for i in range(3):
            trial = list(x)
            trial[i] = max(0.05, trial[i] * (1.0 - step))
            okt, wt = feasible_and_weight(*trial)
            if okt and wt < wgt:
                x, wgt, improved = trial, wt, True
            it += 1
        if not improved:
            step *= 0.5
    set_scale(*x)
    print(f" optimizer: converged. scales skin/stringer/ring = "
          f"{x[0]:.3f} / {x[1]:.3f} / {x[2]:.3f}")
    print(f" final skin t = {struct.skin.thickness:.5g}; "
          f"final weight = {struct.weight():.2f}")
    print(" re-running full analysis at the optimum:")
    run_analysis(struct, cases, vibr, args)


# =============================================================================
def main(argv=None):
    p = argparse.ArgumentParser(
        prog="panda2py",
        description="Educational Python port of the closed-form (Model "
                    "Type 1) analyses of Bushnell's PANDA2, with NASA "
                    "SP-8007 (2020 Rev 2) buckling criteria and knockdown "
                    "factors, for pressure-vessel/launch structural design.")
    p.add_argument("--input", help="JSON input file (see --write-example)")
    p.add_argument("--write-example", metavar="PATH",
                   help="write a documented example input file and exit")
    p.add_argument("--optimize", action="store_true",
                   help="run minimum-weight sizing loop (PANDAOPT analog)")
    p.add_argument("--no-module-fd", action="store_true",
                   help="skip the discretized single-module (BOSOR4-type "
                        "finite difference energy) buckling check and rely "
                        "on the closed-form checks only")
    p.add_argument("--plot", action="store_true",
                   help="write Gruvbox-Light-themed PNG plots (margin "
                        "summary; discretized-module mesh, buckling mode, "
                        "and lambda(m) curve) to --plot-dir")
    p.add_argument("--plot-dir", default="plots",
                   help="output directory for --plot (default: ./plots)")
    p.add_argument("--no-vibration", action="store_true",
                   help="skip the natural-frequency checks")
    p.add_argument("--no-pressure-stabilization", action="store_true",
                   help="ignore the SP-8007 Fig. 4-5 Delta-gamma internal-"
                        "pressure credit (its curve is digitized here; "
                        "disable for maximum conservatism)")
    p.add_argument("--min-lat-freq", type=float, default=None,
                   help="override minimum lateral frequency requirement [Hz]")
    p.add_argument("--min-ax-freq", type=float, default=None,
                   help="override minimum axial frequency requirement [Hz]")
    # quick scalar overrides for parametric studies without editing JSON
    p.add_argument("--radius", type=float, help="override cylinder radius")
    p.add_argument("--length", type=float, help="override cylinder length")
    p.add_argument("--skin-scale", type=float, default=1.0,
                   help="multiply all skin ply thicknesses by this factor")
    p.add_argument("--quiet", action="store_true", help="suppress notes")
    args = p.parse_args(argv)

    if args.write_example:
        with open(args.write_example, "w") as f:
            json.dump(EXAMPLE, f, indent=2)
        print(f"wrote example input to {args.write_example}")
        return 0

    if not args.input:
        p.error("--input FILE is required (or use --write-example)")

    struct, cases, vibr, _ = load_input(args.input)
    if args.radius:
        struct.radius = args.radius
    if args.length:
        struct.length = args.length
    if args.skin_scale != 1.0:
        for ply in struct.skin.plies:
            ply.thickness *= args.skin_scale

    if args.optimize:
        optimize(struct, cases, vibr, args)
    else:
        worst = run_analysis(struct, cases, vibr, args)
        return 0 if worst >= 0 else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
