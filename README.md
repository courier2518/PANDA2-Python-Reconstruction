# Why this project?

During my NASA/TSGC Senior Design project I needed to evaluate shell buckling for a launch vehicle structure. Because commercial student FEA tools were constrained for this application and I wanted to understand the underlying mechanics rather than rely solely on solver output, I implemented the closed-form analytical methodology described in Bushnell's published PANDA2 literature for an isotropic aluminum shell.

---

# panda2py — an educational Python recreation of PANDA2

**Scope:** minimum-weight design & verification of ring- and stringer-stiffened
circular-cylindrical shells (pressure vessels / launch-vehicle stages) under
launch loads — axial & lateral g, bending, torsion, internal/external
pressure — plus a natural-frequency (vibration) check.

**This is an educational Senior-Design port, not flight software.** It
recreates the *closed-form analysis core* of David Bushnell's PANDA2 from the
publicly available theory papers, with NASA SP-8007 (2020 Rev 2) supplying
buckling formulas and knockdown factors. Every equation in the code carries a
citation comment back to one of the two source documents.

---
# Results

![First Run Results](panda2results.png)

---

## 1. Sources

| Tag | Document |
|-----|----------|
| **[P2]** | Bushnell, D., *"PANDA2 — Program for minimum weight design of stiffened, composite, locally buckled panels,"* Computers & Structures, Vol. 25, No. 4, pp. 469–605, 1987. |
| **[SP]** | *NASA SP-8007-2020/REV 2, Buckling of Thin-Walled Circular Cylinders,* NASA Langley, 2020. |

PANDA2's own closed-form buckling expressions ("PANDA-type" theory, Model
Type 1) are contained in a **1983 reference paper (Bushnell, "PANDA —
Interactive program...") that is *not* among the supplied documents.** Where
[P2] merely cites that paper, this port substitutes the mathematically
equivalent smeared-stiffener Donnell-theory formulas of [SP] Eqs. 52–70,
which serve the same role (classical closed-form eigenvalues for stiffened
cylinders) and come with NASA's recommended design knockdown factors.
**This is the single largest substitution in the port** and is called out
again in §5.

---

## 2. What is (and is not) recreated

### Recreated (PANDA2 "Model Type 1" workflow)

| PANDA2 concept | Where in [P2] | panda2py implementation |
|---|---|---|
| Load Set A (eigenvalue-scaled) vs. Load Set B (fixed) | §1, Eq. 1.1: `N_crit = N(B) + λ·N(A)` | `loads.py`, `analysis._interaction_lambda` |
| C(i,j) 6×6 wall constitutive law = CLT ABD | §8.1, §19.5 | `materials.Laminate.abd()` |
| Smeared-stiffener wall stiffness | §8 (concept); formulas from [SP] Eqs. 71–81 | `smeared.smear()` |
| General instability (whole shell, smeared rings+stringers) | §§9–10 concept | [SP] Eq. 52 (axial), Eqs. 64–65 (pressure), Eq. 69 (torsion) in `buckling.py` |
| Panel (inter-ring) instability | §10 | same Eq. 52 machinery, ring bay length, stringers smeared |
| Local skin buckling between stiffeners | §11 | orthotropic-plate biaxial + shear closed forms, `buckling.plate_*` |
| In-plane shear knockdown | Eq. 11.1 (eig w/ shear ÷ eig w/o) | `Rc + Rs² = 1` interaction (Gerard & Becker; see §5.7) |
| Transverse-shear knockdown | Eqs. 8.3, 8.4, 8.6 (K, G_eff, K\*) | `buckling.transverse_shear_K`, `kstar_combined` |
| Stiffener-segment crippling | §15 (internal / end segments as long plates) | `buckling.crippling_internal_Ncr`, `crippling_end_Ncr` |
| Wide-column buckling between rings | §16 (m = 1, curvature neglected) | `buckling.wide_column_Ncr` |
| Max-stress material margins per ply | §12 concept | `analysis` step 8 (ply stress recovery) |
| Minimum-weight sizing loop (PANDAOPT analog) | §§2–5 concept | `cli.py --optimize` coordinate descent |
| PANDA2-style sorted margin table with `**` flags | output format throughout [P2] | `cli.print_margins` |

### Deliberately **excluded** (documented, not silently dropped)

1. **Discretized (BOSOR4-type) skin–stiffener module models** ([P2] §13) —
   PANDA2's finite-difference single-module eigenanalysis. Out of scope for a
   closed-form educational port.
2. **Post-local-buckling / Koiter branch analysis** ([P2] §14) — PANDA2's
   signature locally-post-buckled optimization. Requires the nonlinear
   branch-following machinery; excluded.
3. **Stiffener rolling with web deformation** ([P2] §15 discretized modes).
4. **"Popoff" (peel) constraints** on the stiffener–skin fastening.
5. **Plasticity reduction factors (η)** — analysis is elastic; a Fcy
   material-stress margin is checked instead.
6. **NASA licensing / login workflow** — per project direction.

---

## 3. Package layout

```
panda2py/
├── __init__.py     public API re-exports
├── __main__.py     `python -m panda2py`
├── materials.py    Lamina, Ply, Laminate (CLT ABD = PANDA2 C(i,j)); ply
│                   stress recovery; transverse-shear stiffness [P2 Eq. 8.4]
├── smeared.py      Stiffener (blade/T/J/hat/I) section properties;
│                   smear() = [SP] Eqs. 71–81 eleven smeared constants
├── buckling.py     all buckling eigenvalue formulas (see table above)
├── knockdown.py    γ correlation factors [SP] Eqs. 9–10, 14–15, 28–29,
│                   60–63 and the stiffened-shell constants (0.65 etc.)
├── loads.py        LaunchCondition → shell line loads (Set A / Set B)
├── analysis.py     Structure, analyze() (9 margin families), vibration_check
├── vibration.py    shell breathing modes + beam lateral/axial modes
└── cli.py          argparse CLI, JSON I/O, optimizer, margin table
validate.py         18-check verification suite (run: python validate.py)
example.json        documented two-load-case stiffened tank example
```

---

## 4. Theory summary with citations

### 4.1 Wall constitutive law
Classical Lamination Theory A, B, D matrices are computed per ply
(`materials.py`). [P2] §8.1 identifies PANDA2's C(1..3,1..3) with the
membrane A-matrix and — per the nomenclature of §19.5 — C44/C45/C55/C66 with
D11/D12/D22/D66. A single isotropic ply reproduces
`A11 = Et/(1−ν²)`, `D11 = Et³/12(1−ν²)` exactly (validate.py checks 7–8).

### 4.2 Smeared stiffened wall — [SP] Eqs. 71–81
Eleven smeared constants (Ēx, Ēy, Ēxy, Ḡxy, D̄x, D̄y, D̄xy, C̄x, C̄y, C̄xy,
K̄xy). Conventions per [SP]:
* stiffener moments of area are taken **about the skin reference surface**;
* z is positive **outward** (external stiffeners have positive z̄);
* the skin's twisting contribution to D̄xy equals **2(D12 + 2 D66)** in CLT
  terms — verified by exact reduction to the isotropic case.

### 4.3 Isotropic buckling — [SP] Eqs. 1–39
* **Axial:** kx-minimization form, Eqs. 1–6; γ from Eqs. 9–10
  (`γ = 1 − 0.901(1 − e^(−φ))`, `φ = (1/16)√(r/t)`, valid r/t < 1500 — a
  warning is emitted beyond).
* **Bending:** Eqs. 13–15 (`γ = 1 − 0.731(1 − e^(−φ))`).
* **External lateral pressure:** Eqs. 19–20 with m = 1, n ≥ 2, γ entering
  *squared*; γ = 0.5625 per Eq. 28; long-cylinder oval-mode floor Eq. 27
  with γ = 0.90 (Eq. 29).
* **Hydrostatic:** Eqs. 21–22 (β² → β² + ½, m searched too).
* **Torsion:** Eqs. 33–39; γ^(3/4) = 0.67 moderate-length, γ = 0.80 long.
* **Pressurized compression:** Δγ credit from [SP] Fig. 4-5 — *chart only,
  no equation in the source*; digitized here as a piecewise power-law fit
  (see assumption A-6).

### 4.4 Orthotropic / stiffened buckling — [SP] Eqs. 52–70
* **Axial:** Eq. 52, `Nx = (L/mπ)² · det(A)/det(A₂ₓ₂)` with the A-matrix of
  Eqs. 54–59, minimized over (m, n). [SP] warns Donnell theory errs 10–40 %
  for critical n ≤ 4 versus Love/Sanders theory — panda2py prints this
  warning when triggered.
* **External pressure:** Eqs. 64–65; **torsion:** Eq. 69.
* **Knockdowns:** stiffened axial γ = 0.65, stiffened bending 0.75,
  pressure 0.75, torsion 0.67 ([SP] §4.2 recommendations); orthotropic
  weighted-stiffness γ per Eqs. 60–63 with `φ = (1/29.8)√(r/ρ_g)`,
  `ρ_g = (Dx Dy /(Ex Ey))^{1/4}` — verified to reduce exactly to Eq. 10 in
  the isotropic limit. The **lower** (more conservative) of the constant and
  Eq. 60–63 values is used.

### 4.5 PANDA2-specific pieces — [P2]
* **Transverse shear knockdown**, Eq. 8.3:
  `K = 1/[1 + 1.2·N_euler/(t_eff·G_eff)]`, with G_eff from the series
  formula Eq. 8.4, combined across load components via Eq. 8.6:
  `(1−K*)² = (1−Kx)² + (1−Ky)² + (1−Kxy)²`.
* **Crippling**, §15: internal segments as infinitely long SS–SS orthotropic
  plates, `Ncr = (2π²/b²)(√(D11 D22) + D12 + 2 D66)` (reduces to the
  classical k = 4 plate); end segments with one free edge,
  `Ncr = 12 D66 / b²` (≈ k = 0.425 plate, ~4 % conservative).
* **Wide column**, §16: `N_wc = π² (Dx − Cx²/Ex) / L_ring²`, m = 1, curvature
  neglected — deliberately conservative per Bushnell ("the panel is not
  permitted to derive benefit from its curvature" in this check).

### 4.6 Loads — Set A / Set B ([P2] §1)
`LaunchCondition` converts vehicle-level inputs to shell line loads
(compression-positive):

```
Nx(axial)  = P / 2πr          P = m_supported · g_axial · n_ax
Nx(bend)   = M / πr²          M = m_supported · g_lat · n_lat · L_cg
Nxy(torq)  = T / 2πr²
Ny(hoop)   = p · r            (tension for internal p; relieves via −p·r/2 axially)
```

Inertia-driven loads default into **Set A** (scaled by the eigenvalue λ);
pressures into **Set B** (fixed), matching [P2]'s recommended usage for
pressure-stabilized tanks. Combined loading uses [SP]'s **linear interaction**
(Eqs. 41–47: R_c + R_b = 1, R_c + R_p = 1, R_c + R_t = 1) solved for λ with
`FS·λ·ΣR_A + ΣR_B = 1`; margin = λ − 1.

### 4.7 Vibration (extension — **not in either source**)
Launch vehicles impose minimum payload/stage frequencies, so a check is
included and clearly labeled an extension:
* **Shell breathing modes:** Donnell radial-inertia modes,
  `f = √(S(m,n)/ρ_area) / 2π`, reusing the same condensed stiffness
  `S = det(A)/det(A₂ₓ₂)` as the buckling formulas, n ≥ 2.
* **Beam modes:** Euler–Bernoulli, `EI = πr³Ēx`, `EA = 2πrĒx`;
  λ₁ = 1.87510 (cantilever), 4.73004 (free–free), π (pinned).
* Default requirements 10 Hz lateral / 25 Hz axial (typical LV payload
  planner's-guide values; user-overridable with `--min-lat-freq`,
  `--min-ax-freq`).

---

## 5. Assumptions log (the honest list)

**A-1 — SP-8007 replaces the 1983 PANDA paper.** [P2] repeatedly cites
Bushnell's 1983 PANDA paper for the closed-form buckling formulas; that paper
was not provided. [SP] Eqs. 52–70 provide the same class of smeared Donnell
closed forms with NASA-endorsed knockdowns and are used instead.

**A-2 — Isotropic stiffeners.** [SP] Eqs. 71–81 are written for isotropic
stiffener material on a (possibly laminated) skin; the port keeps that scope.
Composite skins are fully supported; composite *stiffeners* are not.

**A-3 — Hat sections treated as open for torsion constant J.** `J = Σ b t³/3`
for every shape. Real closed hats are much stiffer in torsion; this is
conservative for the K̄xy term.

**A-4 — Local skin buckling load share.** The skin bay carries a fraction of
the total Nx proportional to its membrane stiffness share
(`A11_skin / Ēx_total`) — the standard smeared-panel assumption, consistent
with [P2] §11's use of the *skin* prebuckling state.

**A-5 — Pressure in Set B, inertia in Set A** (defaults; JSON lets you put
any load in either set). Follows [P2] §1's Load-Set discussion.

**A-6 — Δγ pressure-stabilization credit digitized from a chart.**
[SP] Fig. 4-5 has no closed-form equation. A piecewise power-law fit to the
chart is implemented; `--no-pressure-stabilization` disables the credit
entirely for maximum conservatism. Fit error vs. the printed chart is a few
percent — acceptable for education, flagged for anything else.

**A-7 — In-plane shear via interaction, not eigenvalue re-solve.** [P2]
Eq. 11.1 defines the shear knockdown as a ratio of two eigensolutions; the
port uses the classical parabolic interaction `R_c + R_s² = 1`
(Gerard & Becker, standard for plates/shells in shear+compression), which is
the same physics at the fidelity of closed-form design.

**A-8 — Plate shear coefficient from the Whitney/Seydel long-plate fit.**
`θ = √(D11 D22)/(D12+2D66)`; `k = 8.125 + 5.045/θ` for θ ≥ 1. Isotropic check:
k → 13.17, within 0.05 % of the exact 5.34 π² value (validate.py check 6).

**A-9 — Vibration model.** Radial-inertia Donnell shell modes ignore
axial/circumferential inertia coupling (few-% error for thin shells at low n)
and pressure stiffening of modes; non-structural mass is smeared uniformly
(a discrete tip mass on a cantilever would lower f₁ — noted in output).
Frequency requirements are *typical* values, not from either source.

**A-10 — Factors of safety default to 1.4 ultimate** (NASA-STD-5001-style),
2.0 on internal-pressure membrane stress (burst proxy); all overridable per
load case in the JSON.

**A-11 — Elastic analysis only.** No plasticity correction η; instead a
direct σ vs. Fcy margin is reported for skin and stiffener segments.

**A-12 — Stress recovery at ply midplanes**, membrane strains only (bending
strain recovery omitted at this fidelity).

**A-13 — Boundary conditions.** Buckling formulas are the [SP] classical
simply-supported (SS3) forms — [SP] itself notes these with its knockdowns
are the recommended design basis. Beam-mode BCs are user-selectable.

---

## 6. Usage

```bash
# 1. write a fully commented example input
python -m panda2py --write-example example.json

# 2. analyze it (PANDA2-style sorted margin tables per load case)
python -m panda2py --input example.json

# 3. minimum-weight sizing (PANDAOPT analog)
python -m panda2py --input example.json --optimize

# useful switches
python -m panda2py --input example.json \
    --no-pressure-stabilization \   # drop the Fig. 4-5 Δγ credit
    --no-vibration \                # skip frequency checks
    --min-lat-freq 12 --min-ax-freq 30 \
    --radius 2.0 --length 6.0 --skin-scale 1.25
```

Margins print PANDA2-style: sorted ascending, `**` flags negative margins,
`MS = load_allowable/load_applied − 1` (or λ − 1 for eigenvalue checks).

### Input JSON (abridged)
```json
{
  "geometry": {"radius": 1.5, "length": 4.0, "boundary": "cantilever"},
  "materials": {"Al2219": {"type": "isotropic", "E": 73.1e9, "nu": 0.33,
                            "rho": 2840, "Fty": 352e6, "Fcy": 352e6, "Fsu": 220e6}},
  "skin": {"plies": [{"material": "Al2219", "angle": 0, "thickness": 0.004}]},
  "stringers": {"shape": "tee", "spacing": 0.15, "...": "..."},
  "rings":     {"shape": "tee", "spacing": 0.5,  "...": "..."},
  "load_cases": [{"name": "max-Q", "axial_g": 6.0, "lateral_g": 2.0,
                   "supported_mass": 12000, "p_internal": 2.5e5,
                   "fs_buckling": 1.4, "fs_stress": 1.4}],
  "vibration": {"min_lateral_hz": 10, "min_axial_hz": 25}
}
```
(The generated `example.json` is fully commented via `_comment` keys.)

---

## 7. Validation results

`python validate.py` — 18 checks, all passing:

| # | Check | Result |
|---|---|---|
| 1 | γ_axial(r/t = 500) vs hand Eqs. 9–10 | exact |
| 2 | iso axial σ_cr vs 0.605 γ E t/r (Eq. 8) | +1.1 % |
| 3 | long-cylinder external pressure vs oval-mode Eq. 27 (γ = 0.90) | exact, n = 2 governs |
| 4 | orthotropic Eq. 52 on a bare isotropic wall vs isotropic Eq. 1 | 0.0 % |
| 5 | plate shear vs exact 5.34 π² D/b² | −0.05 % |
| 6 | crippling internal vs k = 4 SS-SS plate | exact |
| 7 | crippling end vs k = 0.425 free-edge plate | −4 % (conservative) |
| 8–9 | CLT ABD isotropic reductions (A11, D11, B = 0) | exact |
| 10–11 | smear() no-stiffener == bare skin | exact |
| 12–13 | Eq. 8.3 K limits | exact |
| 14–15 | cantilever & axial-rod first modes vs closed form | exact |
| 16 | linear-interaction λ solve | exact |

End-to-end: `example.json` (r = 1.5 m, L = 4 m, Al-2219 T-stiffened tank,
max-Q 6 g/2 g with 250 kPa internal pressure + unpressurized ground-wind
vacuum case) correctly shows the vacuum case failing local skin buckling
(MS = −0.113); `--optimize` resizes to a feasible 730.8 kg design with the
governing margin driven to +0.0004.

---

## 8. Honest limitations

* Closed-form fidelity only — no discretized module models, no
  post-buckling, no Koiter imperfection branch (PANDA2's deepest features).
* Donnell shallow-shell theory: unconservative for critical n ≤ 4
  (warned in output, per [SP]).
* The Δγ pressure credit is a chart digitization (A-6).
* Vibration model is an engineering extension, not from the sources.
* Not verified against PANDA2 itself (no access) — verified against the
  closed-form limits above.

*Built for a Senior Design project; treat every number as a starting point
for hand-check and FEM correlation, exactly as Bushnell intended PANDA2's
Model Type 1 results to be treated.*
