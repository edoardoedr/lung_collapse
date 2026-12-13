# Fit results

Results of the fits, the evidence behind the design choices and the problems found. Methods and equations are in [METHODOLOGY.md](../METHODOLOGY.md), the plan in [NEXT.md](../NEXT.md). Written by hand until a script produces it.

Sections 1–4 (fits of the code before the 2026-11-16 rewrite) were measured by `scripts/summarize_fits.py` (removed 2026-11-19 with its outputs `analysis/runs.csv`, `compare.csv`, `report.md`, `*.png`; in git: `git show 8cc1308:scripts/summarize_fits.py`). Later runs: `scripts/summarize_runs.py` (`analysis/runs_v2.csv`, `runs_final.csv`; campaign v3: `runs_v3.csv`).

ASSD = mean of fitted → target and target → fitted surface distance, free points only; collapse = 1 − V_collapsed / V_inflated. Failed solves, K, times and stop reasons come from each fit's `result_summary.json`.

## 1. Status

**Current reference (updated 2026-12-02; nothing run since 2026-11-19):**

- 16 patients, all with results (karl19 set up since the `as_triangles` fix, 5g).
- Fits: `fitE_netgen` (q0 and E, ν 0.30, gravity supine, smooth-field wall, Netgen setups, hilum on the collapsed lung; 7d), same results as `fit_final` (gmsh setups, 5g) within mesh effects. 13 patients with E inside the bounds; karl10, karl18, karl23 at a bound (9).
- Rule and leave-one-out: `calibration/E_netgen.json` (log₁₀ E = 3.5380 − 0.012883 × collapse %), run `loo_netgen`: ASSD leave-one-out median 6.45 mm, +0.09 mm over the fit (7d). It is the built-in rule (`eurelaps_lung/data/rules.json`), q0 rule in 7f.
- **Campaign v3 (2026-12-02, 7g):** inflated-lung hilum + compression barrier (onset 0.03), `FEM_v3_{HD,CZ}`, runs `fitE_on003` / `loo_on003`, rule `calibration/E_v3_on003.json` (3.5183 − 0.013229 × collapse %, 13 patients, leave-one-out +0.12 mm median over the fit, no failure). Candidate to replace the built-in rule.

**Runs of the code before the 2026-11-16 rewrite** (hilum-only clamp, no registration; then karl19 stopped at `surface_mesh.clean_surface`, since fixed):

| Run | Loss | Wall | `support_k` | Patients | Notes |
|---|---|---|---|---|---|
| `fit_torch` | one-sided | both | 0 | 15 | superseded by `fit_sym` |
| `fit_sym` | symmetric | no / yes | 0 | 15 / 14 | |
| `fit_sym_k0.001` | symmetric | no / yes | 0.001 | 14 / 14 | wall: rerun one at a time |
| `fit_sym_k0.003` | symmetric | no / yes | 0.003 | 14 / 14 | all 28 run in parallel: times and wall failures not reliable |
| `fit_grad_ap`, `fit_grad_apsi` | one-sided | no | 0 | 15 | superseded by the `_sym` runs |
| `fit_grad_ap_sym`, `fit_grad_apsi_sym` | symmetric | no | 0 | 15 | 2026-11-16 |
| `fit_grad_ap_sym` | symmetric | yes | 0 | 14 | 2026-11-16, after the 2026-10-30 fix, `JOBS=4` |
| `fit_sym_k0.001_{t20,t300,q2}` | symmetric | yes | 0.001 | karl04 | tests of `max_solve_s` and of the q bound |
| `fit_sym_k0.001_fix` | symmetric | yes | 0.001 | karl04 | after the 2026-10-30 fix; stopped by hand at K = 25 (4 min): ASSD 5.88, 11 failed solves, same as before the fix |

- **Every regions wall fit except `fit_sym_k0.001_fix` (karl04, interrupted) predates the 2026-10-30 fix** of the outer rounds (section 7).

## 2. Regions without wall (`fit_sym`)

- 15 patients, no failed solve, 0.2–1.0 min per fit, K = 40 in 12. Stop: "target error reached" in 5, "levels exhausted" in the rest.
- **ASSD median 2.92 mm**, range 2.25–5.00 (patient_2).
- Fitted collapse matches the real one: median gap 0.6 points.
- Rotation (rigid part of the fitted displacement) median 11.0°, large where the collapse is large: karl23 73°, patient_2 44°, patient_1 34°, karl04 32°. Not yet checked in the collapse sequences.
- Some regions sit at the p/E bounds: −1 on karl10 / karl20, 3 on 6 patients.

## 3. Pressure–collapse rule and pattern (regions, 15 patients)

- **Mean p/E = −0.18 + 2.19 × collapse**, r 0.98, max residual 0.17 (collapse 23–86 %). With the support, on 14 patients (collapse ≤ 59 %): −0.03 + 1.82 c (k 0.001, r 0.96), −0.03 + 1.94 c (k 0.003, r 0.99).
- The material alone gives 1.67 × collapse in hydrostatic compression (METHODOLOGY.md, section 3): the rule largely reflects the chosen material (ν). A uniform pressure above p/E 1.67 has no equilibrium; the regions at p/E 3 hold only because they are local.
- **Anterior third > posterior third in 15 / 15; apex < base in 14 / 15.**
- A linear gradient (ap, si, ml) explains only **2–20 %** of the regional p/E variance (R² 0.02–0.20): most of the regional pattern is local and patient-specific.

## 4. Gradient fits (no wall)

Symmetric loss (`fit_grad_ap_sym`, `fit_grad_apsi_sym`, 2026-11-16) next to the one-sided runs (`fit_grad_ap`, `fit_grad_apsi`). ASSD in mm; slopes in p/E across the lung (ap + = anterior, si + = superior); collapse fitted vs real.

| Patient | Collapse | Regions ASSD | ap: one-sided → sym | ap slope | ap + si: one-sided → sym | ap slope | si slope | Fitted collapse ap / ap + si |
|---|---|---|---|---|---|---|---|---|
| karl01 | 25 % | 2.40 | 6.38 → 6.16 | 0.11 | 6.66 → 6.11 | 0.11 | −0.06 | 30 / 30 % |
| karl02 | 53 % | 3.20 | 8.44 → 8.31 | 0.10 | 8.50 → 8.30 | 0.10 | −0.01 | 49 / 49 % |
| karl04 | 51 % | 3.90 | 12.97 → 12.22 | 0.08 | 12.20 → 11.40 | 0.09 | −0.09 | 46 / 45 % |
| karl06 | 23 % | 2.31 | 5.61 → 5.29 | 0.07 | 5.20 → 4.91 | 0.07 | −0.04 | 25 / 24 % |
| karl08 | 28 % | 2.25 | 7.53 → 7.27 | 0.07 | 6.80 → 6.57 | 0.08 | −0.15 | 26 / 26 % |
| karl10 | 56 % | 2.75 | 12.60 → 10.24 | 0.01 | 7.37 → 7.04 | −0.02 | 0.30 | 54 / 56 % |
| karl17 | 24 % | 2.99 | 8.19 → 7.27 | 0.09 | 7.70 → 7.15 | 0.09 | −0.04 | 28 / 28 % |
| karl18 | 31 % | 2.42 | 6.02 → 5.75 | 0 (uniform kept) | 6.03 → 5.75 | 0 | 0 | 29 / 29 % |
| karl20 | 58 % | 3.94 | 12.60 → 12.00 | 0.69 | 11.06 → 10.52 | 0.61 | −0.45 | 69 / 66 % |
| karl23 | 51 % | 3.98 | 28.27 → 16.38 | 0.67 | 27.57 → 16.31 | 0.76 | 0.16 | 62 / 61 % |
| karl24 | 24 % | 2.45 | 6.11 → 5.70 | 0.03 | 5.20 → 5.00 | 0.03 | −0.04 | 26 / 25 % |
| patient_1 | 59 % | 2.93 | 29.74 → 13.79 | 0.34 | 29.42 → 12.48 | 0.23 | −0.24 | 67 / 61 % |
| patient_2 | 86 % | 5.00 | 27.15 → 12.03 | 0.57 | 27.09 → 9.80 | 0.51 | −0.28 | 87 / 85 % |
| patient_3 | 37 % | 2.67 | 8.51 → 8.06 | 0.10 | 8.54 → 8.07 | 0.10 | −0.02 | 39 / 39 % |
| patient_10 | 47 % | 2.92 | 8.79 → 8.56 | 0.21 | 8.06 → 7.84 | 0.20 | −0.08 | 48 / 48 % |
| **median (15)** | | **2.92** | 8.51 → **8.31** | | 8.06 → **7.84** | | | |

- 8–28 solves, ~0.2 min per fit, no failed solve, stop "levels exhausted" everywhere.
- **The symmetric loss repairs the 3 broken cases** (karl23 28 → 16 mm, patient_1 30 → 12–14, patient_2 27 → 10–12): mean p/E off the bound, collapse 61–87 % instead of 94–99 %, ap slope now positive. On the other 12 it gains 0.2–0.5 mm (karl10 ap 2.4).
- **Collapse:** fitted vs real median gap 2.5 points (ap) / 2.4 (ap + si), max 11 / 10 (karl23, karl20 over-collapse; karl04 under-collapses 5). The earlier systematic over-collapse is gone.
- **Mean p/E = −0.00 + 1.82 × collapse** (ap, r 0.96): close to the hydrostatic 1.67 c of the material.
- **Shape:** still 2.7× the regions (median 7.8–8.3 vs 2.9 mm); worst karl23 16, patient_1 12–14, karl04 / karl20 11–12.
- **ap slope > 0 (anterior more load) in 13 / 15**, 0 in karl18 (uniform best: the optimiser lowers the rms but not the mean error, which picks the best state) and in karl10 (it prefers si).
- **si slope < 0 (apex less load) in 12 / 15** (+0.30 karl10, +0.16 karl23, 0 karl18), as in the regions (apex < base 14 / 15). Not gravity in a supine scan. si gains > 1 mm only on karl10 (3.2), patient_2 (2.2), patient_1 (1.3); median gain 0.3 mm.
- Rotation of the fitted displacement lower than with the regions: karl23 23–28° (regions 73°), patient_2 35–38° (44°), patient_1 20–23° (34°).

### 4b. Gradient `ap` with the wall (`fit_grad_ap_sym` in `_wall`, 2026-11-16, k = 0, `JOBS=4`, after the 2026-10-30 fix)

14 patients (not patient_2). ASSD in mm; "regions + wall" = `fit_sym` / `fit_sym_k0.001` with the wall, **before the fix**, so their failures are not directly comparable.

| Patient | Collapse | ap no wall | **ap + wall** | ap slope (no wall → wall) | Fitted collapse | Failed / solves | min | Regions + wall (k 0 / 0.001) | Regions no wall |
|---|---|---|---|---|---|---|---|---|---|
| karl01 | 25 % | 6.16 | **5.76** | 0.11 → 0.26 | 28 % | 0 / 24 | 0.5 | 3.55 / 3.70 | 2.40 |
| karl02 | 53 % | 8.31 | **5.30** | 0.10 → 0.33 | 49 % | 4 / 27 | 8.4 | 6.57 / 6.49 | 3.20 |
| karl04 | 51 % | 12.22 | **8.62** | 0.08 → 0.45 | 46 % | 4 / 22 | 9.4 | 8.33 / 5.58 | 3.90 |
| karl06 | 23 % | 5.29 | **4.95** | 0.07 → 0.21 | 21 % | 0 / 26 | 0.5 | 2.33 / 2.36 | 2.31 |
| karl08 | 28 % | 7.27 | **6.76** | 0.07 → 0.19 | 25 % | 0 / 20 | 0.4 | 2.23 / 2.46 | 2.25 |
| karl10 | 56 % | 10.24 | **10.31** | 0.01 → 0.02 | 54 % | 0 / 18 | 0.2 | 4.54 / 3.75 | 2.75 |
| karl17 | 24 % | 7.27 | **6.10** | 0.09 → 0.27 | 24 % | 3 / 22 | 7.0 | 4.81 / 3.52 | 2.99 |
| karl18 | 31 % | 5.75 | **5.75** | 0 → 0 (uniform kept) | 29 % | 0 / 8 | 0.1 | 2.25 / 2.42 | 2.42 |
| karl20 | 58 % | 12.00 | **9.80** | 0.69 → 0.79 | 64 % | 8 / 25 | 16.6 | 7.35 / 6.02 | 3.94 |
| karl23 | 51 % | 16.38 | **14.24** | 0.67 → 1.09 | 61 % | 8 / 23 | 15.6 | 13.14 / 11.89 | 3.98 |
| karl24 | 24 % | 5.70 | **5.60** | 0.03 → 0.03 | 26 % | 0 / 16 | 0.2 | 4.24 / 2.43 | 2.45 |
| patient_1 | 59 % | 13.79 | **12.58** | 0.34 → 0.41 | 63 % | 5 / 21 | 11.3 | 11.37 / 7.52 | 2.93 |
| patient_3 | 37 % | 8.06 | **7.92** | 0.10 → 0.19 | 41 % | 2 / 21 | 4.5 | 6.25 / 3.61 | 2.67 |
| patient_10 | 47 % | 8.56 | **7.51** | 0.21 → 0.28 | 46 % | 6 / 21 | 12.5 | 5.95 / 3.98 | 2.92 |
| **median (14)** | | 8.19 | **7.14** | | | | 7.0 | 5.38 / 3.73 | 2.84 |

- **Shape:** the wall improves the gradient fit in 12 / 14 (equal on karl10, karl18), median 8.2 → 7.1 mm; most on karl04 (−3.6), karl02 (−3.0), karl20 (−2.2), karl23 (−2.1). karl02 with gradient + wall (5.3) beats the regions + wall fits (6.5–6.6). Still 2.5× the regions without wall.
- **Collapse** matched as without wall (median gap ~3 points; karl23 61 vs 51 %, karl20 64 vs 58 %). Wall penetration ≤ 0.52 mm (within `wall_settle_mm`), 0–54 points slightly beyond.
- **Failed solves 40 / 294 (14 %)** vs 146 / 496 (29 %) for the regions + wall (k 0, before the fix) and 25–26 % with k 0.001 / 0.003. Zero failures in 6 / 14 patients (karl01, 06, 08, 10, 18, 24: small collapse or small slope). Failures concentrate where collapse and slope are large: karl20 and karl23 8 each (32–35 %), patient_10 6, patient_1 5. Failed attempts by cause (summed): unsettled outer rounds 268, Newton `maxit` 160 (74 on karl23), time 147, inverted 3. Same causes as before (corners, section 7): the gradient halves the failure rate but does not remove it. Part of the gain may be the 2026-10-30 fix itself (karl04 regions after the fix: still 11 failures).
- Time: median 7 min (0.1–0.5 min without failures; 8–17 min with failures, ~20–40 s per solve).
- **The wall makes the ap slope larger, not smaller:** ×2–3 on karl01/02/06/08/17/patient_3, ×5 on karl04. Without the wall a strong anterior load pushes the lung backwards out of the cavity; with the wall the posterior side rests on it, so a larger gradient becomes usable. The hypothesis of section 5 (the no-wall slope stands in for the wall) was wrong.

## 5. Physical reading of the pressures

- p/E is an equivalent surface load lumping elastic recoil, weight and the support of the neighbouring organs.
- **Mean level:** mostly the volumetric response of the material (section 3).
- **Anterior > posterior:** probably gravity in the supine scan (now the proposed load model, METHODOLOGY.md section 8). The inflated lung carries its weight through the vertical gradient of pleural pressure, which the pneumothorax removes; with a stress-free reference the collapse load is uniform + linear in height, slope ρ g per unit height. A body force on top would count gravity twice. Hence E ≈ ρ g L / slope (L = AP depth).
- E estimate (ρ = 250 kg/m³ assumed, ρ g = 2.45 Pa/mm; L = AP extent of the free surface, 167–232 mm): E = ρ g L / θ_ap from the symmetric `ap` fits, 13 patients with θ_ap > 0.03 (not karl10, karl18): **median 4.4 kPa, range 0.74 (karl20) – 12.8 (karl24), ×17**. p0 = (mean p/E) E: 0.9–5.6 kPa. ap + si gives the same within 15 % except karl24 / patient_1.
- Low E (0.7–1.3 kPa) in the 4 largest-rotation / largest-collapse cases (karl20, karl23, patient_2, patient_1), where the slope is 0.3–0.7.
- **With the wall** (section 4b, 12 patients with θ_ap > 0.03): **median 1.7 kPa, range 0.46 (karl23) – 2.9 (karl08), ×6**, plus karl24 at 12.7 (slope 0.03, i.e. no gradient needed). Much tighter than without wall (×17): 8 of 12 between 1.1 and 2.9 kPa. Lowest still in karl23 (0.46), karl20 (0.64), patient_1 (1.07), karl04 (1.13). p0 = (mean p/E) E: 0.5–1.6 kPa (karl24 5.6). Order of magnitude plausible for lung tissue and for the transpulmonary pressure of an inflated lung; not proven.
- **E from no-wall fits is not reliable; the wall fits are the ones to use.** A common E (~1.7 kPa) is the next test: one parameter fewer per patient, with the slope then fixed by ρ̄ g L / E.
- **Common-E scan, first attempt (2026-11-16, `gravity_E_Pa` 1000 / 1700 / 3000, wall): not usable.** 27 of 42 fits stopped at the first solve (time limit 120 s): the fit started from rest with the whole gravity term, i.e. the lung's unbalanced weight on the wall from the first increment (more failures for lower E, larger slope: 13 / 14 at 1000, 10 / 14 at 1700, 4 / 14 at 3000). In several of the other 15 the result is just the starting q0 = 0.5 (karl20 E 3000: collapse 30 vs 58 %), because the best state is chosen by the mean distance while the optimiser lowers the rms (same as karl18 in section 4). Fixed in the code (continuation `gravity_prefit`, `best_by: "rms"`); scan to rerun.

### 5b. Common-E scan with the wall (`fit_gE1000`, `fit_gE1700`, `fit_gE3000`, 2026-11-16)

Fixed ap slope = ρ̄ g L / E (ρ̄ 250 kg/m³), only the mean p/E fitted, wall k = 0, `best_by: "rms"`, continuation `gravity_prefit` [0, 0.5] + bisection. ASSD in mm; "free" = `fit_grad_ap_sym` with the wall (slope fitted, section 4b; picked by mean, not rms).

| Patient | free: ASSD (slope, E kPa) | E 1.0 | E 1.7 | E 3.0 | best |
|---|---|---|---|---|---|
| karl01 | 5.76 (0.26, 1.6) | not reached | **5.76** | 5.85 | 1.7 |
| karl02 | 5.30 (0.32, 1.6) | not reached | **5.36** | 6.67 | 1.7 |
| karl04 | 8.62 (0.45, 1.1) | not reached (0.75 of the gravity term) | **9.16** | 10.45 | 1.7 |
| karl06 | 4.95 (0.21, 2.6) | interrupted | 4.98 | **4.96** | flat |
| karl08 | 6.76 (0.18, 2.9) | not reached | **6.71** | 6.78 | flat |
| karl10 | 10.31 (0.02, –) | not reached | not reached | **10.59** | 3.0 (no gradient wanted) |
| karl17 | 6.10 (0.27, 2.1) | interrupted | not reached | **6.45** | – |
| karl18 | 5.75 (0, –) | 9.23 | 8.24 | **6.72** | 3.0 (no gradient wanted) |
| karl20 | 9.80 (0.79, 0.64) | **11.40** | 13.87 | 15.65 | ≤ 1.0 |
| karl23 | 14.24 (1.09, 0.46) | **15.52** | 17.21 | 20.83 | ≤ 1.0 |
| karl24 | 5.60 (0.03, 12.7) | interrupted | 6.03 | **5.64** | 3.0 |
| patient_1 | 12.58 (0.41, 1.1) | not reached | **12.98** | 14.05 | 1.7 |
| patient_3 | 7.92 (0.19, 2.3) | not reached | **7.85** | 7.89 | flat |
| patient_10 | 7.51 (0.28, 1.8) | not reached | **7.40** | 8.55 | 1.7 |
| **12 with E 1.7 and 3.0: median / mean** | 7.14 / 7.90 | | 7.62 / 8.80 | 7.33 / 9.50 | |

- **E = 1.7 kPa common to all:** within 0.5 mm of the patient's own free slope on 8 of 12 (karl01/02/06/08, patient_3/10 equal or better; karl24 +0.4, patient_1 +0.4), karl04 +0.5. Large loss only on karl18 (+2.5: wants no gradient), karl20 (+4.1) and karl23 (+3.0: want a much stronger one, E ~0.5 kPa).
- **Outliers at both ends:** karl10 / karl18 want no gradient at all; karl20 / karl23 (largest rotation, ~1/3 failed solves with the free slope) want 2–3× the gradient of 1.7 kPa. The E 1 kPa fits help them (11.4, 15.5) but stay worse than the free slope.
- **Failed solves almost gone:** at E 1.7 / 3.0, 0 failed solves in 22 of 26 finished fits (karl06 6, karl24 2), 0.3–2.4 min per fit, vs 40 / 294 and 7 min median with the free slope. Moving only q0 keeps the optimiser away from the trial loads that stall the wall rounds.
- **E 1 kPa is mostly not reachable:** 8 of 14 stopped in the continuation (karl04 at 0.75 of the gravity term: every further step hits the 120 s limit with unsettled wall rounds), 3 interrupted by hand; the interrupted ones (karl06, karl17, karl24, run with older code) exported a prefit state and are **not valid** (they are still in `runs.csv`; fixed in the code since). Valid at E 1 kPa: karl18, karl20, karl23.
- **Reading:** one E of ~1.7 kPa (ρ̄ / E = 0.15 s²/m², the quantity really fixed) describes the gravity gradient of most patients at almost no cost in shape; the transferable model is then p0 (from the collapse %) + this fixed slope. The remaining spread (karl10 / karl18 none, karl20 / karl23 much more) is patient-specific: stiffness, density, inflation level, or something the gradient stands in for (mediastinum / heart). E < 1.5 kPa is blocked by the wall solver, not shown to be unphysical.
- The relative slope θ_ap / mean p/E (= ρ g L / p0) is not constant either (0.07–0.59).

### 5c. Common-E scan with the rewritten code and the smooth-field wall (`runs/gE700` … `gE3000`, 2026-11-17)

14 patients (all but karl19 and patient_2), gravity supine, only q0 fitted, smooth-field wall, cold start, `newton_maxit` 30 (the configs were changed to 50 afterwards), `scripts/fit_cohort.py --jobs 4`. Table: `analysis/runs_v2.csv` (`scripts/summarize_runs.py`). ASSD in mm.

| Patient | E 0.7 | E 1.0 | E 1.3 | E 1.7 | E 3.0 | best E | target collapse | collapse at best | p0 at best |
|---|---|---|---|---|---|---|---|---|---|
| karl01 | 5.93 | 5.67 | 5.60 | **5.58** | **5.58** | 1.7–3.0 | 25 % | 28 % | 817 Pa |
| karl02 | 5.94 | 5.23 | **5.10** | 5.40 | 6.63 | 1.3 | 53 % | 49 % | 1049 Pa |
| karl04 | **8.36** | 8.45 | 8.65 | 9.00 | 10.17 | ≤ 0.7 | 51 % | 44 % | 491 Pa |
| karl06 | 6.15 | 5.50 | 5.11 | 4.95 | **4.88** | ≥ 3.0 | 23 % | 22 % | 1104 Pa |
| karl08 | 7.20 | 6.54 | **6.48** | 6.51 | 6.50 | 1.3–3.0 | 28 % | 25 % | 541 Pa |
| karl10 | 12.95 | 12.26 | 11.86 | 11.51 | **10.28** | ≥ 3.0 | 56 % | 54 % | 2778 Pa |
| karl17 | 6.22 | 6.15 | 6.00 | **5.99** | 6.29 | 1.7 | 24 % | 25 % | 683 Pa |
| karl18 | 9.29 | 8.87 | 8.49 | 8.06 | **6.41** | ≥ 3.0 | 31 % | 38 % | 1979 Pa |
| karl20 | **9.57** | 10.86 | 11.97 | 13.18 | 15.11 | ≤ 0.7 | 58 % | 60 % | 711 Pa |
| karl23 | **12.85** | 14.81 | 15.47 | 16.03 | 17.97 | ≤ 0.7 | 51 % | 46 % | 548 Pa |
| karl24 | 7.91 | 6.91 | 6.39 | 6.03 | **5.60** | ≥ 3.0 | 24 % | 25 % | 1259 Pa |
| patient_1 | **12.13** | 12.26 | 12.46 | 12.81 | 13.77 | ≤ 0.7 | 59 % | 57 % | 673 Pa |
| patient_10 | **6.40** | 6.62 | 6.87 | 7.24 | 8.27 | ≤ 0.7 | 47 % | 44 % | 468 Pa |
| patient_3 | 7.77 | 7.72 | 7.66 | **7.64** | 7.65 | flat | 37 % | 40 % | 1172 Pa |
| **median** | 7.84 | 7.32 | 7.26 | 7.44 | 7.14 | best per patient: 6.45 | | | |
| **mean** | 8.48 | 8.42 | 8.44 | 8.56 | 8.94 | best per patient: 7.66 | | | |

- **Solver:** 556 solves in 70 fits, **none failed**; 0.3–1.4 min per fit. Newton reached 30 iterations inside 12–42 solves per E value (more at low E), always recovered by smaller steps. Against the exact wall the points go up to 3.4–3.7 mm beyond the margin (smoothed field: within tolerance).
- **No E is common to the patients.** The cohort mean is flat between 0.7 and 1.7 kPa (8.42–8.56 mm) and the median between 1.0 and 3.0 (7.1–7.4): a common value of ~1–1.3 kPa costs ~0.8 mm against the best E per patient (median 6.45, mean 7.66). But 9 of 14 patients have their best at an end of the scanned range, in opposite directions: karl04, karl20, karl23, patient_1, patient_10 want E ≤ 0.7 kPa (a stronger gradient), karl06, karl10, karl18, karl24 want E ≥ 3 kPa (a weaker one).
- **The preferred E goes with the collapse:** the five that want a low E have collapsed by 47–59 %, three of the four that want a high E by 23–31 % (karl10, 56 %, is the exception; karl02, 53 %, sits at 1.3). A lung that has collapsed more behaves as softer against its weight. Possible readings: the tissue softens in compression more than the Neo-Hookean law does; the dependent lung is denser (ρ̄ / E is what is fitted); or the gradient stands in for something else (mediastinum, heart). To quantify it: fit E per patient (now possible) and plot E against the collapse %.
- **Sensitivity:** for 8 patients the ASSD changes by less than 1 mm over the whole range; the choice of E matters for karl20 (9.6 → 15.1), karl23 (12.9 → 18.0), karl18 (9.3 → 6.4), karl10, karl24, karl04.
- The fitted collapse is within 7 points of the target on all patients (karl04 44 vs 51 %, karl18 38 vs 31 %).

**E fitted per patient (`runs/fitE`, 2026-11-17).** q0 and E both fitted (E start 1.3 kPa, bounds 0.2–20 kPa), same settings as the scan, `newton_maxit` 50. 14 patients (patient_2 missing from the output), 151 solves, **none failed**, 0.2–1.7 min per fit.

| Patient | E fitted | q0 | p0 | collapse fit / target | ASSD fitE | best of the scan |
|---|---|---|---|---|---|---|
| karl01 | 1.29 kPa | 0.461 | 593 Pa | 27 / 26 % | 5.60 | 5.58 |
| karl02 | 1.02 kPa | 0.795 | 809 Pa | 49 / 53 % | 5.22 | 5.10 |
| karl04 | 0.61 kPa | 0.731 | 447 Pa | 47 / 51 % | 8.51 | 8.36 |
| karl06 | 1.76 kPa | 0.363 | 640 Pa | 22 / 23 % | 4.93 | 4.88 |
| karl08 | 1.72 kPa | 0.429 | 738 Pa | 25 / 28 % | 6.48 | 6.48 |
| karl10 | **19.3 kPa (upper bound)** | 0.931 | (18 kPa, not meaningful) | 54 / 56 % | 9.80 | 10.28 |
| karl17 | 1.31 kPa | 0.371 | 486 Pa | 24 / 24 % | 5.99 | 5.99 |
| karl18 | **20 kPa (upper bound)** | 0.586 | (12 kPa, not meaningful) | 34 / 31 % | 5.64 | 6.41 |
| karl20 | 0.31 kPa | 0.904 | 281 Pa | 58 / 58 % | 7.95 | 9.57 |
| karl23 | **0.20 kPa (lower bound)** | 0.519 | 104 Pa | **40 / 51 %** | 7.61 | 12.85 |
| karl24 | 3.59 kPa | 0.421 | 1511 Pa | 25 / 25 % | 5.55 | 5.60 |
| patient_1 | 0.64 kPa | 0.991 | 630 Pa | 59 / 59 % | 12.10 | 12.13 |
| patient_10 | 0.58 kPa | 0.653 | 377 Pa | 44 / 47 % | 6.35 | 6.40 |
| patient_3 | 1.63 kPa | 0.704 | 1148 Pa | 41 / 37 % | 7.66 | 7.64 |
| **median / mean** | 1.29 kPa (11 in bounds) | | | | **6.41 / 7.10** | 6.45 / 7.66 |

- **Shape:** median 6.41, mean 7.10 mm, better than any common E (mean 8.42–8.94) and than the best scanned value per patient (mean 7.66): the gain is on the patients whose optimum was outside 0.7–3 kPa (karl23 12.85 → 7.61, karl20 9.57 → 7.95, karl18 6.41 → 5.64).
- **Three at a bound.** karl10 and karl18 go to the upper bound: they want no gravity gradient at all, so E (and p0 = q0 E) is not identified there; only q0 means something. karl23 goes to the lower bound and still collapses 11 points less than its target (40 vs 51 %): to match the shape it gives up volume, so the model is missing something on this lung.
- **E decreases with the collapse.** On the 11 patients inside the bounds: log₁₀ E = 3.69 − 0.0168 × collapse % (r = −0.83, p = 0.001), i.e. E ≈ 1.8 kPa at 25 % collapse and ≈ 0.7 kPa at 50 % (Spearman −0.77, p = 0.005; with karl10 / karl18 / karl23 included −0.48, p = 0.09). The more a lung has collapsed, the stronger the effect of its weight needed to reproduce its shape.
- **Reading, not settled.** What is fitted is ρ̄ / E. The Neo-Hookean law has no stiffening in compression, and a real lung does stiffen, which would predict the opposite trend; so the trend is more likely a load the model lacks (mediastinum / heart pushing on the medial surface, diaphragm) that grows with the collapse and that the gravity gradient stands in for, or a dependent lung denser than the mean. karl10 (56 % collapse, no gradient wanted) does not fit the trend.
- **Use:** a prediction from the collapse % alone is now possible: q0 from the volume (forward `volume_ratio`) and E from the regression above. To test it: leave-one-out (NEXT.md).

**Forward runs (karl04, E 1.7 kPa, `volume_ratio` 0.55).** Supine (`v2_forward`): the first guess q0 = 0.75 from the hydrostatic response gave 55.2 % at once (1 solve, 21 s); ASSD vs the real collapsed lung 8.97 mm, the same as the fit. Supine CT → left lateral decubitus (`v2_lateral`, body force): converged in 1 solve (60 s), volume 54.7 %, rigid part 13° / 25.6 mm, 3.1 mm beyond the wall margin; ASSD 24.1 mm against the supine collapsed lung, as expected for another position (there is no lateral scan to compare with).

**ν fitted with q0 and E (`runs/fitEnu`, 2026-11-17).** karl04, karl06, karl20; E start 1.3 kPa, bounds 0.2–20 kPa; ν start 0.40, bounds 0.25–0.48; otherwise as `fitE`. 45 solves, none failed, ~0.5 min per fit.

| Patient | ν | E [kPa] fitEnu / fitE | q0 fitEnu / fitE | p0 [Pa] fitEnu / fitE | ASSD fitEnu / fitE | collapse fit / target |
|---|---|---|---|---|---|---|
| karl04 | 0.250 (lower bound) | 0.67 / 0.61 | 0.301 / 0.731 | 201 / 447 | 8.23 / 8.51 | 48 / 51 % |
| karl06 | 0.250 (lower bound) | 2.18 / 1.76 | 0.151 / 0.363 | 328 / 640 | 4.79 / 4.93 | 22 / 23 % |
| karl20 | 0.266 | 0.41 / 0.31 | 0.467 / 0.904 | 190 / 281 | 7.84 / 7.95 | 59 / 58 % |

- ν falls monotonically from 0.40 at every evaluation and stops at or near the lower bound; the shape gains only 0.1–0.3 mm ASSD, far below the residual error.
- ν trades off against q0: the volume is set by ~q0 / (K/E) (K/E 1.67 at ν 0.40, 0.67 at 0.25), and q0·E/K stays nearly constant (karl06 0.218 → 0.226, karl04 0.439 → 0.452). So **p0 alone is not identified, only p0 / K**: p0 changes by ×~2 with ν.
- E moves by only +10–30 %: the gravity gradient, and the E(collapse %) trend, do not depend on ν.
- Conclusion: ν is not identifiable from the collapsed shape; keep it fixed (from the literature) and always report p0 with the ν used.

### 5d. Is the pleural cavity larger than the lung? (2026-11-17)

There is one CT per patient, with the pneumothorax; the model's "inflated lung" is its pleural cavity (METHODOLOGY.md section 7, item 13). Hypothesis: the cavity is enlarged by the pneumothorax (chest wall, mediastinum, diaphragm), more so in the larger ones, and the low E of the large collapses compensates for it. Test from the input surfaces (`Input_Data/`, read with numpy on the Mac; same measures as `scripts/cavity_volumes.py`; table `analysis/cavity.csv`): cavity, collapsed and contralateral lung (sum of its lobes) volumes; enlargement = (cavity / contralateral) / normal ratio (right / left 1.15); E from `fitE` (ν 0.40) and `fitE_nu30`, patients with E at a bound left out. All surfaces closed; the collapse % against the cavity equals the fits' target.

| Patient | side | cavity mL | collapsed mL | contralateral mL | enlargement | collapse vs cavity | vs expected volume | E fitE_nu30 |
|---|---|---|---|---|---|---|---|---|
| karl01 | L | 2135 | 1584 | 2269 | 1.08 | 26 % | 20 % | 1468 |
| karl02 | R | 4976 | 2357 | 2671 | 1.62 | 53 % | 23 % | 1129 |
| karl04 | R | 5460 | 2658 | 4460 | 1.06 | 51 % | 48 % | 685 |
| karl06 | R | 3101 | 2384 | 2982 | 0.90 | 23 % | 31 % | 2089 |
| karl08 | R | 3695 | 2657 | 4026 | 0.80 | 28 % | 43 % | 2599 |
| karl10 | L | 2788 | 1231 | 2743 | 1.17 | 56 % | 48 % | (bound) |
| karl17 | L | 3088 | 2346 | 3773 | 0.94 | 24 % | 29 % | 1460 |
| karl18 | L | 1924 | 1338 | 3676 | 0.60 | 30 % | 58 % | (bound) |
| karl19 | R | 2182 | 751 | 2413 | 0.79 | 66 % | 73 % | — |
| karl20 | L | 2490 | 1036 | 2211 | 1.30 | 58 % | 46 % | 446 |
| karl23 | L | 2610 | 1270 | 2969 | 1.01 | 51 % | 51 % | (bound) |
| karl24 | L | 2185 | 1651 | 1904 | 1.32 | 24 % | 0 % | 3732 |
| patient_1 | L | 2800 | 1152 | 3161 | 1.02 | 59 % | 58 % | 719 |
| patient_10 | L | 4010 | 2122 | 3897 | 1.18 | 47 % | 37 % | 650 |
| patient_2 | L | 5350 | 740 | 2596 | 2.37 | 86 % | 67 % | 403 |
| patient_3 | L | 2758 | 1741 | 3451 | 0.92 | 37 % | 42 % | 1450 |

- **Enlargement:** median 1.06 (IQR 0.93–1.24), range 0.60–2.37. 11 of 16 are within 0.8–1.2, i.e. within the normal individual right / left variability: for most patients the cavity is close to the expected lung volume and is a fair reference; the outliers are patient_2 (2.37), karl02 (1.62), karl24 (1.32), karl20 (1.30) above and karl18 (0.60) below. The spread is far larger than any plausible enlargement (and below 1 in 6 patients): the contralateral lung is a noisy reference (individual right / left ratio, disease, segmentation). Outliers: patient_2 (2.37, cavity 5.3 L against a 2.6 L right lung), karl02 (1.62), karl18 (0.60).
- **It does not explain the E trend.** log₁₀ E against the collapse % measured on the cavity: r −0.87 (`fitE_nu30`, 12 patients), −0.84 (`fitE`, 11); against the enlargement: −0.51 / −0.21; against the collapse % measured on the expected volume: −0.75 / −0.69, weaker, not stronger. With both in one regression the enlargement coefficient is positive (+0.26 per unit), the opposite of the hypothesis.
- **E(collapse %) with ν 0.30** (`fitE_nu30`, 12 in bounds, patient_2 included): log₁₀ E = 3.63 − 0.0135 × collapse %, i.e. ≈ 2.0 kPa at 25 %, 0.9 kPa at 50 % (ν 0.40: 1.9 / 0.7). karl10, karl18 at the upper bound, karl23 at the lower bound, as with ν 0.40.
- **Trachea shift** (x of the top 15 mm of the airways against the middle of the two lateral extents): not usable as a mediastinal-shift proxy (karl19 99 mm, patient_3 −43 mm, karl08 −32 mm towards the pneumothorax).
- **patient_6** (CT before the pneumothorax 6_1, CT with it 6_3; no cavity segmented in 6_3 yet): left lung before 1972 mL (L / R 0.75), collapsed 1180 mL, i.e. a **true collapse of 40 %**. The right lung is **22 % smaller** in 6_3 (2646 → 2060 mL): different inspiration between the scans and / or compression by the mediastinal shift. The contralateral lung therefore changes a lot with the pneumothorax and the breathing state, which explains why it is a noisy reference above.
- **Reading:** with this measure the cavity enlargement is not what drives E down; the measure is too noisy to exclude a moderate enlargement. The direct test is patient_6 (CT before the pneumothorax, NEXT.md).

### 5e. Lung density from the CT of the pneumothorax (2026-11-17)

The CTs (`Input_CT/<p>.nii[.gz]`, one per patient, with the pneumothorax) are now available. `scripts/ct_density.py` (Mac env `lungct`; table `analysis/ct_density.csv`) voxelises the cavity, the collapsed lung and the contralateral lobes on the CT grid and converts HU to density, ρ = (HU − HU_air) / (−HU_air) g/mL, HU_air = median of the pleural air eroded by 2 mm. Only air leaves a collapsing lung, so mass = Σ ρ over the collapsed lung and **ρ̄ of the inflated lung = mass / V_cavity**.

- **Alignment of CT and surfaces is right** on all 16: pleural-air core −974 to −1038 HU, mask volumes equal to the surface volumes, no collapsed voxel outside the cavity. Mean HU of the whole pleural-air region is higher (−746 to −796) on karl17, karl18, karl24: something denser than air between lung and cavity (effusion, or a collapsed segmentation tighter than the lung): to look at in Slicer.
- **ρ̄ (inflated) median 163 kg/m³, range 85–294** (assumed 250). Collapsed lung 0.18–0.87 g/mL (patient_2 −130 HU: almost airless).
- **Mass check on patient_6** (two scans): left lung 446 g before the pneumothorax, 332 g collapsed (−26 %); right lung 548 → 598 g (+9 %). So the mass is reliable to ~±25 % only (partial volume at the border of a tight segmentation, blood leaving the collapsed lung by hypoxic vasoconstriction, different scans). Right-lung density 0.207 → 0.290 g/mL between the scans.
- **The density does not explain the E trend; it makes it steeper.** ρ̄ is lower where the collapse is larger (r −0.60, 12 patients with E in bounds) and goes with the fitted E (Spearman +0.81). Since only ρ̄ / E is identified, E = E_fit · ρ̄ / 250: the spread grows (sd log E 0.29 → 0.39) and log₁₀ E = 3.60 − 0.0181 × collapse % (r −0.86), ≈ 1.4 kPa at 25 %, 0.5 kPa at 50 %. Large-collapse lungs are lighter per cavity volume, yet the fit wants a stronger gravity load: the gradient stands in for something other than the weight.
- **Cavity enlargement from the mass** (V_expected = mass / ρ_contralateral, contralateral lung of the same CT): 0.49–3.79, r +0.47 with the volume-ratio measure of 5d; not reliable either, because the contralateral lung is itself denser during the pneumothorax (patient_6: +40 %) and differs between patients (karl19, patient_2 ~0.38 g/mL).
- **Density by AP thirds** of the collapsed lung (posterior / anterior): 1.1–2.4 in 12 of 16 (dependent lung denser), < 1 on karl04, karl20, patient_10 and **karl10 (0.43, anterior third 0.94 g/mL)**: karl10 is one of the two patients that want no gravity gradient. To look at in Slicer.
- **Does the measured ρ̄ help predict the load?** Prediction setting (user, 2026-11-17): inputs = inflated lung, collapse %, ρ̄; q0 from the volume, the gravity slope s_g = ρ̄ g L / E from a rule. Leave-one-out on the 12 `fitE_nu30` patients with E in bounds, error of the predicted log₁₀ s_g: rule E(collapse %) with ρ̄ = 250 for all rms 0.18 (×1.5); s_g(collapse %) 0.20; s_g(collapse %, ρ̄) 0.20 (coefficient of log ρ̄ −0.5, physics says +1); E(collapse %) with the measured ρ̄ 0.27 (×1.8), worse; no rule (constant s_g) 0.34 (×2.2). **The measured density makes the prediction worse**: the needed slope depends on the collapse %, not on the weight. log₁₀ s_g = −0.96 + 0.0141 × collapse % (0.25 at 25 %, 0.55 at 50 %).
- **Inflated lung of a new patient** (`ct_density.py --config ... ` without a collapsed lung: mean density, air calibrated in the trachea): patient_6_1, the only real inflated lung (CT before the pneumothorax), **208 kg/m³** (1971 mL, −775 HU, 410 g). Check: karl04's cavity treated the same way gives 89 kg/m³ against 85 from the mass method. The cohort's ρ̄ (mass / cavity, median 163) is lower than this real lung: larger cavity, or a different breathing state.
- **Mass of the two lungs (2026-11-19, contralateral volume = sum of its lobe surfaces):** collapsed-lung mass / contralateral mass (ρ_contra × V_contra) 0.24–1.88; expected ≈ 0.8 for a left and ≈ 1.2 for a right collapsed lung (patient_6 before the pneumothorax: 446 / 548 g = 0.81, densities 0.208 / 0.207 g/mL). Within ±30 % of the expectation on 9 of 16; off: karl19 0.24 (contralateral 0.37 g/mL), patient_2 0.63 (0.39 g/mL), karl08 1.88 (contralateral 0.089 g/mL), karl10 1.64 (heart in the collapsed segmentation, 5h), karl01 1.24, karl04 0.77. The contralateral density itself is physiological on most (median 0.17 g/mL, 0.13–0.29 on 13 of 16); the disagreement with ρ̄ = mass / cavity comes mostly from the cavity volume (cavity / contralateral lung 0.52–2.06: karl02 1.86, patient_2 2.06, karl18 0.52), i.e. from the reference, not from the densities. For the barrier, φ_t must be relative to the model's reference (tissue volume / V_cavity = mass / (1050 V_cavity)), which needs the mass; the contralateral density gives it only where the cavity equals the true lung volume.
- **Use:** the shape fits do not change (only ρ̄ / E matters); the measured ρ̄ rescales the reported E and p0 = q0 E per patient, with ~±25 % uncertainty.

### 5f. Leave-one-out prediction from the collapse % (± the CT density) (2026-11-17)

`scripts/leave_one_out.py --fit-run fitE_nu30 --rule E | E_rho | sg_rho` (runs `loo`, `loo_rho`, `loo_sgrho`). Prediction setting: inputs = inflated lung, collapse %, optionally ρ̄ from the CT (5e); ν 0.30; q0 from the volume (forward `volume_ratio`, collapse reached within 0.5 points everywhere); the gravity slope from a rule fitted on the other patients (12 with E in bounds). ASSD of the prediction minus ASSD of the patient's own `fitE_nu30`, mm:

| Rule | inputs | slope error | median | mean | max | failed |
|---|---|---|---|---|---|---|
| `E`: E(collapse %), ρ̄ = 250 | collapse % | ×1.52 | +0.20 | +0.26 | +0.90 (karl02) | 0 |
| `E_rho`: material E(collapse %), weight from the measured ρ̄ | collapse %, ρ̄ | ×1.84 | +0.10 | +0.43 (11) | +1.99 (karl02) | patient_2 (E 59 Pa, slope 4.6) |
| `sg_rho`: slope(collapse %, log ρ̄) | collapse %, ρ̄ | ×1.60 | +0.09 | +0.19 | +0.66 (karl24) | 0 |

- **The prediction from the collapse % alone costs ~0.2 mm** against the patient's own fit (median 6.42 vs 6.22 mm, mean 7.32 vs 7.06): the error is the model's (5–12 mm), not the rule's. A ×1.5–2 error in the slope moves the shape by less than 1 mm on these 12.
- **The measured density does not help.** As a physical weight (`E_rho`) it is the worst (mean +0.43, karl02 +2.0 mm, patient_2 does not converge); as a free predictor (`sg_rho`) it gains 0.07 mm on the mean over `E`, not significant on 12 patients, with an unphysical sign (denser → smaller slope).
- **The three patients with E at a bound** (not in the rule) cost +1.8 to +5.6 mm with every rule: karl10 and karl18 (fit with no gradient) and karl23 (fit with the strongest gradient). That is where the model needs something else (5c, 5e).
- Decision proposed: the rule `E` (collapse % only, ν 0.30, ρ̄ 250 as a nominal value), log₁₀ E = a + b × collapse % on all 12; ρ̄ from the CT only to report E and p0 in physical units.

### 5g. Final fit and prediction, 16 patients (`runs/fit_final`, `runs/pred`, 2026-11-17)

Settings: ν 0.30, gravity supine, smooth-field wall. `fit_final`: q0 and E fitted (E 0.2–20 kPa), as `fitE_nu30` (identical results on the 15 shared patients) plus karl19, now set up (`as_triangles` fix). `pred`: `scripts/predict_cohort.py`, forward from the patient's collapse % with the E rule (fitted on 12 of these patients, so not a leave-one-out: see 5f for that). Table `analysis/runs_final.csv`. No failed solve (165 in the fits, 44 in the predictions; 1–8 solves per prediction).

| Patient | collapse | E fit | q0 | p0 | ρ̄ CT | E / p0 at ρ̄ CT | ASSD fit | E rule | ASSD pred | diff |
|---|---|---|---|---|---|---|---|---|---|---|
| karl01 | 25 % | 1468 | 0.240 | 352 | 294 | 1726 / 413 | 5.53 | 1937 | 5.39 | −0.13 |
| karl02 | 53 % | 1129 | 0.398 | 449 | 170 | 766 / 305 | 5.16 | 832 | 5.93 | +0.77 |
| karl04 | 51 % | 685 | 0.377 | 258 | 85 | 234 / 88 | 8.36 | 869 | 8.71 | +0.35 |
| karl06 | 23 % | 2089 | 0.186 | 389 | 173 | 1445 / 269 | 4.82 | 2084 | 4.84 | +0.01 |
| karl08 | 28 % | 2599 | 0.236 | 614 | 182 | 1893 / 447 | 6.39 | 1784 | 6.48 | +0.09 |
| karl10 | 56 % | (bound) | 0.466 | — | 285 | — | 10.31 | 751 | 13.08 | +2.77 |
| karl17 | 24 % | 1460 | 0.184 | 269 | 157 | 918 / 169 | 5.99 | 2029 | 5.91 | −0.08 |
| karl18 | 31 % | (bound) | 0.297 | — | 249 | — | 5.84 | 1653 | 8.47 | +2.62 |
| karl19 | 65 % | 728 | 0.655 | 477 | 98 | 286 / 187 | 8.66 | 564 | 8.59 | −0.07 |
| karl20 | 58 % | 446 | 0.547 | 244 | 120 | 215 / 118 | 8.02 | 700 | 8.50 | +0.48 |
| karl23 | 51 % | (bound) | 0.483 | — | 230 | — | 9.17 | 872 | 13.90 | +4.72 |
| karl24 | 25 % | 3732 | 0.212 | 792 | 191 | 2853 / 606 | 5.49 | 2000 | 5.78 | +0.29 |
| patient_1 | 59 % | 719 | 0.510 | 367 | 114 | 327 / 167 | 11.82 | 692 | 11.81 | −0.01 |
| patient_10 | 47 % | 650 | 0.310 | 202 | 118 | 308 / 96 | 6.05 | 992 | 6.32 | +0.27 |
| patient_2 | 86 % | 403 | 0.903 | 364 | 120 | 193 / 175 | 9.51 | 295 | 9.62 | +0.11 |
| patient_3 | 37 % | 1450 | 0.354 | 513 | 135 | 782 / 276 | 7.52 | 1365 | 7.49 | −0.03 |

E and p0 in Pa, ASSD in mm; "(bound)": E at the bound of the fit, E and p0 not identified (karl10 19 kPa, karl18 20 kPa, karl23 0.2 kPa).

- **13 patients with E in bounds:** fit median 6.39 / mean 7.18 mm, prediction 6.48 / 7.34; difference median +0.09, mean +0.16, max +0.77 mm (karl02). Predicting from the collapse % alone is as good as fitting, for these.
- **3 at a bound (karl10, karl18, karl23):** +2.6 to +4.7 mm; prediction 13.1, 8.5, 13.9 mm. All 16: prediction median 7.98, mean 8.18 mm (no deformation: median 14.8 mm).
- **karl19** (new): E 728 Pa, in line with the rule (564 predicted at 65 %); the fit over-collapses (76 vs 65 %: it trades volume for shape), the prediction at the exact volume has the same ASSD (8.59 vs 8.66) but a larger maximum error (60 vs 40 mm).
- **Rule with karl19** (13 patients): a 3.617, b −0.0130, within 5 % of the coded rule over 25–80 %: rule kept.
- The volume of the prediction matches the target within 0.2 points on all 16.

### 5h. Segmentation check from the CT (`scripts/qa_segmentation.py`, 2026-11-17)

Label 1: HU > −100 inside the collapsed lung (2 mm from its border, blobs ≥ 5 mL); label 2: HU > −500 between the collapsed lung and the cavity. Labelmaps `results/<p>/qa_segmentation.nrrd`.

- **Dense inside the collapsed lung:** 3–11 % (73–204 mL) in 13 patients, medial-posterior: the hilar vessels and dependent atelectasis, normal. **karl10: 437 mL (36 %)**, central-medial, anterior third at 0.94 g/mL: heart / mediastinum inside the collapsed segmentation (user, 2026-11-17: karl10 to be re-segmented). patient_2: 494 mL (67 %), posterior: the lung at 86 % collapse is almost airless (−130 HU), probably real; karl19: none.
- **Tissue between lung and cavity:** none or < 16 mL in 9 patients. **karl17 98 mL (15 HU), karl24 81 mL (84 HU)**: anterior-basal, not dependent, so not an effusion: diaphragm / abdomen / heart inside the cavity segmentation. **karl18 80 mL (27 HU)**, lateral-basal: the same or a small effusion. patient_1 33 mL and patient_2 98 mL, posterior (dependent), water density: pleural effusion (real; the lung cannot occupy it).
- karl10 and karl18 are two of the three patients the model fails on (5g): their segmentation is the first suspect.

### 5i. Fitted p0 against the physiological recoil pressure (2026-11-17)

p0 = q0 · E is the uniform transpulmonary pressure released by the pneumothorax, i.e. the mean elastic recoil pressure of the lung in the reference state (METHODOLOGY.md 3.1–3.2). Physiological reference, static recoil pressure Pst(l) (esophageal balloon, healthy adults, upright):
- **Turner, Mead & Wohl, J Appl Physiol 25:664–671, 1968** (doi:10.1152/jappl.1968.25.6.664; 44 subjects aged 13–61, standing, expiratory limb; Table 3 read from the PDF): Pst at 50 % TLC median 4.2 cmH₂O (1.2–8.7), at 60 % TLC 6.4 (2.9–12.4), at TLC 32 (19–69). FRC is 39–64 % of TLC (median 55 %, seated plethysmograph, rising +0.18 % TLC per year). Interpolated at each subject's FRC (our computation): **recoil at FRC median 4.8 cmH₂O (1.7–10.6)**, 4.7 (1.7–6.7) for the 17 subjects ≥ 40 years. Recoil falls with age at every volume, e.g. at 60 % TLC Pst = 9.92 − 0.0957 × age (≈ 4.2 cmH₂O at 60 years).
- **Milic-Emili et al., J Appl Physiol 21:749–759, 1966** (doi:10.1152/jappl.1966.21.3.749; 9 seated men): transpulmonary pressure at TLC mean 38 cmH₂O (26–68); pleural gradient ≈ 0.2 cmH₂O/cm (METHODOLOGY.md 3.1).
- "Pulmonary Function Testing", Murray & Nadel's Textbook of Respiratory Medicine (PMC7158317, doi:10.1016/B978-1-4557-3383-5.00025-7): about 12 cmH₂O to hold three fourths of TLC. From `analysis/runs_final.csv` (1 cmH₂O = 98.1 Pa):

| | n | p0 median | p0 range | p0 at ρ̄ CT median (range) |
|---|---|---|---|---|
| `fit_final`, E in bounds | 13 | 367 Pa (3.7 cmH₂O) | 202–792 Pa (2.1–8.1 cmH₂O) | 187 Pa (88–606) |
| `fit_final`, E at a bound | 3 | — | karl23 97, karl18 5943, karl10 8847 Pa | — |
| `pred` (E rule), all | 16 | 383 Pa (3.9 cmH₂O) | 297–438 Pa (3.0–4.5 cmH₂O) | 245 Pa (116–508) |

- **p0 matches the recoil at FRC**: fitted median 3.7 cmH₂O (2.1–8.1), Turner et al. at FRC median 4.8 (1.7–10.6), 4.7 above 40 years; predictions 3.0–4.5. It is far below the recoil at TLC (32–38 cmH₂O) and below the 12 cmH₂O at three fourths of TLC: the reference lung behaves as a lung at its resting volume. Turner's subjects were standing; supine the FRC, and with it the recoil, is lower, so the agreement holds within this uncertainty. Only the three patients at a bound of E are off (karl10 / karl18 60–90 cmH₂O, karl23 1 cmH₂O), and there p0 is not identified.
- **p0 hardly depends on the collapse %** (13 in bounds: r −0.31 against the collapse %, while q0 has r +0.96): the collapse % comes from E, not from p0. The E rule therefore amounts to a nearly constant released pressure, p0 ≈ 300–440 Pa in all 16 predictions. A rule "p0 fixed at ~370 Pa, E = p0 / q0" would be its physical restatement.
- **The pressure scale comes from ρ̄.** Only q0 and ρ̄ / E are identified by the shape, so p0 = q0 ρ̄ g L / s_g is proportional to the assumed density, i.e. to the pleural gradient ρ̄g = 2.45 Pa/mm: p0 / (ρ̄ g) ≈ 150 mm, the mean recoil equals the pleural gradient over ~15 cm of height. With the measured gradient of Milic-Emili et al. (0.2 cmH₂O/cm, ρ̄ ≈ 200 kg/m³) p0 would be 0.8 × these values (median ≈ 3.0 cmH₂O); with the CT density (median 163 kg/m³) a median 187 Pa (1.9 cmH₂O). Both are still the order of the resting recoil.
- **Change (user, 2026-11-17): ρ̄ = 200 kg/m³ in the model** (the measured gradient), E default 1360 Pa and E rule a = 3.5332: the shapes of every fit and prediction are unchanged, E and p0 of the runs above (all at ρ̄ 250) become × 0.8, i.e. p0 median 294 Pa = 3.0 cmH₂O (fit) and 306 Pa = 3.1 cmH₂O (prediction), still inside Turner's FRC range.
- Caveats: the reference is taken stress-free (METHODOLOGY.md 7, item 1), so p0 is the released pressure to first order, without the prestress stiffening; surface tension is in E and ν, not separate; the "inflated lung" is the pneumothorax cavity (5d), and the breathing state of the CT is not known.

### 5j. Emphysema from the CT, and the trapped air (2026-11-19, `scripts/ct_density.py`, `analysis/ct_density.csv`)

Phase A of the plan "Emphysema and compression limit" (NEXT.md; METHODOLOGY.md 2 and 3.4.1). For both lungs: LAA%−950 / LAA%−910 (% of voxels below, HU calibrated on the pleural air of the scan) and Perc15, **after a 3×3×3 median filter**, 2 mm inside the border and outside the airway lumen (dilated by one voxel); the contralateral lung also per lobe. In the collapsed lung, the low-attenuation air (filtered ρ < 0.05 g/mL, i.e. < −950 HU) still in it: V_LAA,col, the air that did not leave. φ_tissue = mass / 1050 / V_cavity; φ_trapped,obs = V_LAA,col / V_cavity; retention r = V_LAA,col / (f_e,contra V_cavity). The columns of 5e are unchanged.

**Noise.** A first version without the filter gave patient_10 11.3 %, but the user sees no emphysema on its CT. On thin-slice scans (0.8 mm: patient_10, patient_1, patient_3) the noise alone (SD ~100–130 HU in the pleural air) puts normal lung below −950 HU. Filtered: patient_10 11.3 → 1.0 %, patient_1 19.2 → 4.2 %, karl04 26.8 → 7.3 %, karl01 19.2 → 2.0 %, while the true emphysema stays (karl08 60.6 → 64.7 %, karl17 41.1 → 35.8, patient_3 39.6 → 32.8, karl06 34.5 → 22.8) and lies in clusters ≥ 65 mm³ (99 % of it, against scattered voxels before).

| Patient | LAA%−950 contra | LAA%−950 collapsed | Perc15 contra (HU) | collapse | φ_tissue | φ_trapped,obs | r | E fit (Pa) |
|---|---|---|---|---|---|---|---|---|
| karl08 | **64.7** | 32.3 | −1001 | 28 % | 0.173 | 0.228 | 0.35 | 2599 |
| karl17 | **35.8** | 27.1 | −977 | 24 % | 0.150 | 0.193 | 0.54 | 1460 |
| patient_3 | **32.8** | 20.6 | −982 | 37 % | 0.128 | 0.131 | 0.40 | 1450 |
| karl06 | **22.8** | 17.3 | −963 | 23 % | 0.165 | 0.136 | 0.60 | 2089 |
| karl02 | 13.7 | 11.5 | −935 | 53 % | 0.162 | 0.054 | 0.39 | 1129 |
| karl20 | 11.3 | 20.9 | −931 | 58 % | 0.115 | 0.080 | 0.70 | 446 |
| karl04 | 7.3 | 7.0 | −938 | 51 % | 0.081 | 0.040 | 0.55 | 685 |
| patient_1 | 4.2 | 0.6 | −933 | 59 % | 0.108 | 0.007 | – | 719 |
| karl10 | 4.0 | 2.3 | −920 | 56 % | 0.271 | 0.010 | – | (bound) |
| karl24 | 2.4 | 3.1 | −890 | 24 % | 0.182 | 0.030 | – | 3732 |
| karl01 | 2.0 | 1.9 | −887 | 26 % | 0.280 | 0.024 | – | 1468 |
| karl23 | 1.9 | 1.1 | −859 | 51 % | 0.219 | 0.007 | – | (bound) |
| patient_10 | 1.0 | 0.3 | −912 | 47 % | 0.113 | 0.003 | – | 650 |
| karl18 | 0.8 | 0.0 | −913 | 30 % | 0.237 | 0.001 | – | (bound) |
| karl19 | 0.7 | 0.0 | −911 | 66 % | 0.093 | 0.000 | – | 728 |
| patient_2 | 0.0 | 8.1 | −760 | 86 % | 0.114 | 0.011 | – | 403 |

collapse = 1 − V_collapsed / V_cavity; E of `fit_final` (ρ̄ 250); r not given where f_e < 5 % (the ratio of two small numbers).

- **7 of 16 emphysematous** (LAA%−950 ≥ 5 %): karl08 severe (65 %, upper lobe 77 %), karl17, patient_3, karl06 (23–36 %), karl02, karl20, karl04 (7–14 %); all karl but patient_3. The phase of the scan is unknown (the contralateral lung may or may not be ventilated during the pneumothorax): the ranking is more robust than the absolute values. To check against the clinical list (plan A3).
- **Visual check (user, 2026-11-19, `analysis/emphysema_review.md`):** below 5 % the index does not separate emphysema from none: karl24 (2.4 %, bullae), patient_10 (1.0 %), karl10 (4.0 %, large peripheral bullae) have it; karl01 (2.0 %), patient_1 (4.2 %), karl18, karl19 and karl23 (1.9 %: dark clusters outside the lung, segmentation error) do not. Bullae are evident to the eye but small in volume (1–3 % of the lung). The model uses the volume fraction (φ changes by < 0.02 below 4 %); the yes / no label is visual.
- **Bilateral:** LAA%−950 of the contralateral and of the collapsed lung, Spearman +0.82 (p 10⁻⁴). The collapsed lung **still holds emphysematous air**: 7–32 % of its voxels below −950 HU in the 7, ≤ 3 % in the others (patient_2 8 %: its collapsed lung is almost airless, −130 HU, these are small air pockets).
- **Trapped fraction r** in the 7: median **0.54** (0.35–0.70): about half of the emphysematous air is still in the lung after the pneumothorax. Default of `physics.barrier.trapped_fraction`.
- **Emphysema and collapse:** LAA%−950 against the collapse %, Spearman −0.46 (p 0.07): the emphysematous lungs collapse less (median 37 vs 51 %). Against the fitted E (13 in bounds) +0.49 (p 0.09): part of the E(collapse %) rule may be emphysema (a lung that keeps its air looks stiff). Against the fit ASSD −0.29 (p 0.27).
- **Group medians (for the barrier):** emphysematous (n = 7): ρ̄_0 157 kg/m³, φ_tissue 0.150, f_e 0.23, r 0.54, φ_trapped,obs 0.13; the others (n = 9): ρ̄_0 191, φ_tissue 0.18, f_e 0.02, trapped 0.007.
- **Bound check (plan A5):** φ = φ_tissue + 0.54 f_e is below the observed V_collapsed / V_cavity on all 16 (margin 0.02 on patient_2, 0.15–0.56 on the others). For the surgical collapse it gives a smallest volume of 0.10–0.52 of the cavity: at most 48 % collapse for karl08, 66–71 % for karl17 / patient_3 / karl06, 70–90 % for the others.
- Caveats: r is measured at the end of a pneumothorax, not of a VATS deflation with an open bronchus and suction (probably less trapped air: r is then an upper value); φ_tissue has the ±25 % of the mass and the cavity-enlargement error of 5e.

### 5k. Compression barrier, first checks (2026-11-19, Mac, numpy core, `tests/test_barrier.py`)

`physics.barrier` (METHODOLOGY.md 3.4.1): energy κ⟨J_on − J⟩₊³/(J − φ), κ 1, onset 0.1. One tetrahedron: force and tangent against finite differences ~1e-9, zero above J_on, divergent at φ, J ≤ φ rejected. karl04 (smooth wall, gravity slope 1.4e-3 /mm, ν 0.30):
- q0 0.2 with φ 0.10: no tet below J_on (J min 0.42), result identical to Neo-Hookean (difference 0): the barrier does not touch the cohort-like collapses.
- **q0 1.2 (≈ 12 mmHg at E 1.36 kPa):** Neo-Hookean *does* converge (the clamp and the isochoric term hold it), but at **6.6 % of the volume, J min 0.005, 91 % of the volume below the tissue fraction**: unphysical. With the barrier (φ 0.15): **20.8 %**, J min 0.159, 91 % of the volume in the barrier zone, 70 Newton iterations; tangent with the barrier active vs FD 5e-7.
- So at surgical pressures the final volume is set by φ (here 1.39 φ), not by E: what the barrier is for. Server checks (Phase C) pending.

### 5l. Collapse position: turned while collapsing vs turned inflated (2026-12-02, branch `exp/live-surgery-simulation`)

A new patient from the 3D Slicer extension (left lung, inflated 3071 mL, 927 nodes / 3932 tets, hilum on the inflated lung), collapse 50 %, E 783 Pa from the rule, ν 0.30. Supine, prone and lateral (healthy side down: `right_lateral`) from the extension (torch, turned while collapsing: `turn: "collapsing"`); the same problem with the numpy test core for the turned-inflated runs (the numpy core reproduces the extension's supine and lateral runs to 1e-14 mm, the prone one to 0.1 mm: a different number of volume-search solves). Mean displacement of the 414 free surface nodes, LPS [mm] (x + = left, y + = posterior, z + = superior):

| Run | x | y | z | |
|---|---|---|---|---|
| supine | −1.6 | **+21.0** | 6.3 | sags posteriorly |
| prone, turned while collapsing | 2.0 | **−50.2** | 6.7 | anterior, 2.4 × the supine sag: body force 2γ along −y |
| prone, turned inflated | −2.9 | **−17.1** | 5.9 | anterior, the supine sag mirrored |
| lateral, turned while collapsing | **−14.7** | **−9.4** | 1.5 | right **and anterior**: body force γ(−x − y), 45° between lateral and prone |
| lateral, turned inflated | **−12.8** | 1.7 | 3.3 | right only (towards the mediastinum) |

Lateral collapsing vs inflated: mean 14.8 mm, max 32 mm apart; prone: mean 42, max 95 mm. Domenico Riggio's observation ("lateral looks prone-like") is the anterior component of the body force (METHODOLOGY.md 3.3). Decided (Domenico Riggio, 2026-12-02; accepted by the user on merging into `main`, 2026-12-03): the default for a collapse position other than the CT's is `turn: "inflated"`; supine is not to change (identical in both modes). Not validated against a lateral collapsed CT (none exists).

Confirmed in 3D Slicer (torch, the extension with the branch installed, 2026-12-02): supine identical to the previous run (0 mm on all free nodes), lateral and prone as in the table above.

### 5m. Vessels and tumour on the Slicer patient (2026-12-02, branch `exp/live-surgery-simulation`)

**Vessels / airways as stiffness regions (planning numbers).** The extension's airway, artery and vein surfaces voxelised at 1 mm: inside the left lung (3116 mL) arteries 45 mL, veins 47 mL, airways 4 mL (the lung mask leaves out the central bronchi); the trees cover both lungs and the mediastinum (to clip). Local radius of the vessel volume mostly 1.5–3 mm, never above 5. On the current mesh (3932 tets, edge ~19 mm) a tet "touching" a vessel is 52 % of the tets: a SOFA-like ROI there stiffens half the lung. Proxy of the trees pruned at the third branching (calibre >= 4 mm connected to the hilum): 49 mL, 1.6 % of the lung. ROI by "centroid inside" on cells of size h, against that tree: h 2 mm volume 0.83 / Dice 0.81, 3 mm 0.87 / 0.73, 4 mm 0.74 / 0.62, 6 mm 0.38 / 0.36, 19 mm nothing; "touching" overestimates the volume 1.6× at 2 mm, 2.3× at 3 mm. Tetrahedra needed when refining only around the tree (+ one element of margin), coarse elsewhere: ~34 k at 4 mm, ~58 k at 3 mm, ~136 k at 2 mm (uniform 3 mm: ~1 M). Not implemented: waiting for the real pruned trees and the stiffness values.

**Tumour tracking (fem/tumour.py), numpy core.** A 10 mm sphere (4.2 mL) 45 mm below the pleura, 83 mm from the hilum; collapse 50 %, 10 frames. Lung displacement identical with and without the tumour (0 mm). Supine: centroid moved 19.8 mm (L −12.1, P +9.5, S +12.4), depth 45.5 → 38.1 mm, tumour volume 4.2 → 2.4 mL; lateral (turned inflated): 18.5 mm (L −14.6, P −7.6, S +8.5), depth 33.3 mm. Distance travelled by the centroid over 10 frames (supine): 21.1 mm (path length) for 19.8 mm of straight displacement; tumour volume −22 % at 27 % collapse, −41 % at 50 % (passive: the tumour shrinks with the parenchyma; a solid tumour would not). The last frame equals the run's result. `test_tumour`: a linear displacement field is carried exactly, an outside tumour refused.

### 5n. Model accurate: trees in the mechanics, first run (karl01, 2026-12-08/09, cloud, torch CPU)

Trees: karl01's pruned airways, arteries, veins (segmented on the pneumothorax CT, i.e. collapsed) pulled back to the inflated lung through the v2 Netgen fit `fitE_netgen` (barycentric map of the fitted deformation, points outside the fitted lung moved with the closest surface node): a sample to develop on, not the final inflated trees. Parenchyma E 1273 Pa, q0 0.2426 (that fit), supine, no barrier (no CT here). **Placeholder** tree materials: airways 50×, vessels 10× the parenchyma, ν 0.45.

| Model | Mesh | Collapse | ASSD | Time (1 solve) |
|---|---|---|---|---|
| fast | 735 nodes, 2779 tets (as the v2 setup) | 27.8 % | 5.505 mm (= the v2 fit) | 12 s |
| accurate, trees = parenchyma (mesh only) | 8895 nodes, 50 063 tets | 28.2 % | 5.555 mm | 6.9 min |
| accurate, placeholder materials | same | 24.2 % | 5.284 mm | 4.3 min (64 Newton iterations) |

Mesh: 1850 size points (h 2.0–8.0 mm, median 2.5), Netgen 13 s; tetrahedra in the trees: airways 102 (2.8 mL), arteries 2392 (43.1 mL), veins 2598 (40.8 mL), voxel volumes 3.0 / 43.2 / 42.4 mL. The refined mesh alone collapses 0.4 points more (the coarse mesh is slightly stiff); the stiff trees reduce the collapse at the same pressure by 4 points: with the rule's collapse % the pressure search will raise p0 to compensate. Time: ~4 s per Newton iteration at 50 k tets (26.6 k free dofs), of which **SuperLU's factorisation ~3.4 s** (tangent assembly 0.35 s, residual 0.03 s): the linear solve, not torch, is the cost. Speed-ups (2026-12-09, model accurate only; `fast` bit-identical, max difference 0.0): SuperLU with a symmetric minimum-degree ordering (`linear_ordering: "symmetric"`, factorisation 3.4 → 2.2 s, same solution to 3e-14; tried and dropped: ILU + GMRES 2.5–3.2 s, a geometric nested dissection 4.2 s; torch has no CPU sparse solver) and modified Newton (`newton_reuse`: keep the factorisation while each step cuts the residual by 20 %): one solve 258 → 140 s (r 0.5), 129 s (r 0.8, default), 153 s (r 0.95; 0.8: 192 iterations, 37 factorisations); collapse equal to 1e-7 points. On this 2-core cloud machine: collapse to 70 % in 2 solves 2.7 min, then 10 frames 3.5 min (21 s each); total 6.4 min.

**What the table shows, and what not** (Edoardo, NEXT.md review, 2026-12-09). The ASSD is measured on the lung surface only: there is no ground truth for the trees. All three rows use the E and q0 fitted with model fast, which favours the fast model, and their collapses differ (27.8 vs 24.2 %), so the lower ASSD of the accurate row does **not** mean a better model. 5n shows that model accurate runs (mesh, a material per group, convergence, times), not that it is more accurate: that is tests T0–T4 (NEXT.md), with fits of each model and equal collapses.

**One path for the structures** (2026-12-09, 0.5.0): the trees became structures like the tumour (`inputs.airways` / `arteries` / `veins`, `physics.materials.<structure>`, all through `fem/structures.py`); the model is accurate when a given structure has a material of its own. Same karl01 inputs: fast (trees passive) bit-identical to the run above (max difference 0.0), accurate the same mesh (8895 nodes, 50 063 tets, the labels shifted by one: the tumour is label 1) and the same collapse to 1e-12 points (24.194349685596 %, max surface difference 0.0). The trees are now written with each run (`<tree>.vtp`, per frame `sequence/<tree>_###.vtp`), cut to the lung: these pulled-back trees reach up to 15 cm outside it (the mediastinal parts), 84 % of the airway, 58 % of the artery and 52 % of the vein triangles were cut (> 5 mm outside). Their points moved 4.0 / 9.9 / 13.7 mm on average in fast, 2.1 / 7.5 / 11.4 mm in accurate (the stiff trees move less). Reading the trees once per run (cached in `structures.load`): the fast run with the three trees and 4 frames 32 s (83 s when each of forward, results and sequence read them).

**A tumour with its own material** (synthetic: a ball of 1 cm radius, 22.8 mm below the pleura of karl01, with the three trees, all placeholders: tumour 5× the parenchyma, ν 0.45). The rule for the trees, h = 1.5 r at the medial points, refines nothing in a ball (one medial point, h = 15 → 8 mm): 65 tetrahedra in the tumour. With the compact rule (h = R / 3 in all its voxels, `fem_setup.structures.compact_elements`): 3.3 mm, 558 tetrahedra, mesh 9052 nodes / 50 986 tets (+157 nodes). Collapse 24.0 % (24.2 without the stiff tumour), tumour centroid moved 16.1 mm, depth 22.8 → 21.6 mm, tumour volume −3.4 % (a passive tumour follows the parenchyma: −41 % at 50 % collapse in 5m). One solve 3.5 min.

**Element size in the vessels: asked vs obtained** (karl01, mesh only, 2026-12-09). The rule h = clip(1.5 r, 2, 8) mm is imposed by Netgen `RestrictLocalH` at the medial points only (one per 2 mm cell), and Netgen does not reach it: the tetrahedra tagged as vessels have a median size of 4.3 mm (edge of the regular tetrahedron of the same volume; airways 4.9, parenchyma 5.1, fast mesh 18 mm) while the median vessel is 3 mm wide: **less than one element across a vessel**. Volume right (arteries 43.1 vs 43.2 mL of voxels), shape and bending stiffness not (P1 tetrahedra, one across: too stiff). The size imposed in every voxel of the vessels instead (a test script, not in the package; grading 0.3):

| Size asked in the vessels | Obtained (median) | Across a 3 mm vessel | Nodes | Tets | Tets in the vessels | Parenchyma (median) | Netgen |
|---|---|---|---|---|---|---|---|
| medial rule (now) | 4.3 mm | < 1 | 8 895 | 50 063 | 4 990 | 5.1 mm | 13 s |
| 2 mm | 2.7 mm | ~1 | 18 839 | 108 168 | 24 603 | 3.9 mm | 35 s |
| 1.5 mm | 2.0 mm | ~1.5 | 36 872 | 212 982 | 66 525 | 3.0 mm | 58 s |
| 1 mm | 1.3 mm | 2–3 | 102 708 | 598 695 | 236 073 | 1.9 mm | 178 s |

At 1 mm the whole lung is refined (vessels everywhere, the grading fills the gaps): ~300 k unknowns, a server (GPU) run. The size has to come from a convergence study (NEXT.md).

**Model accurate in the Slicer extension** (karl01 left lung from its segmentation, Mac M2, collapse 60 %, E 530 Pa from the rule, placeholder materials: at this E the vessels are 24.5x and the airways 121x the parenchyma). Mesh 9164 nodes / 51 716 tets (tumour 115, airways 64, arteries 1867, veins 2485). Fast vs accurate: p0 326 vs 445 Pa for the same collapse (59.5 / 59.9 %); tumour moved 47.9 vs 45.9 mm, volume −66 vs −13 %; airways moved 5.6 vs 1.8 mm on average, arteries 14.5 vs 8.9, veins 20.7 vs 15.7; parenchyma near the compression limit 33 vs 53 % of the volume. Time 63 s vs 11 min (first solve 4.4 min, 4 more 10–60 s, 10 frames 4.7 min).

## 6. Wall and tangential support

**Medians over 14 patients** (patient_2 excluded from the wall runs):

| | ASSD | Range | No failed solve | Failed solves (total) | K = 40 reached | Rotation | Collapse gap (points) |
|---|---|---|---|---|---|---|---|
| No wall, k = 0 | 2.83 | 2.25–3.98 | 14 | 0 | 11 | 10.9° | 0.6 |
| No wall, k = 0.001 | 2.53 | 2.17–4.57 | 13 | 20 | 11 | 8.4° | 0.7 |
| No wall, k = 0.003 | 2.52 | 2.24–6.20 | 10 | 61 | 7 | 6.1° | 1.0 |
| Wall, k = 0 | 5.38 | 2.23–13.14 | 3 | 146 | 1 | 12.5° | 2.8 |
| Wall, k = 0.001 | 3.72 | 2.36–11.89 | 4 | 136 | 0 | 8.0° | 1.7 |
| Wall, k = 0.003 | 3.07 | 2.27–14.54 | 5 | 158 | 2 | 5.4° | 1.6 |

**Per patient**, ASSD mm (failed solves, K reached):

| Patient | No wall k 0 | k 0.001 | k 0.003 | Wall k 0 | k 0.001 | k 0.003 |
|---|---|---|---|---|---|---|
| karl01 | 2.40 (0, 40) | 2.30 (0, 40) | 3.30 (16, 25) | 3.55 (14, 8) | 3.70 (12, 8) | 6.27 (14, 4) |
| karl02 | 3.20 (0, 40) | 2.90 (0, 40) | 2.72 (0, 40) | 6.57 (12, 4) | 6.49 (11, 4) | 2.71 (11, 40) |
| karl04 | 3.90 (0, 40) | 3.21 (0, 40) | 3.26 (0, 40) | 8.33 (14, 4) | 5.58 (22, 14) | 5.03 (10, 14) |
| karl06 | 2.31 (0, 25) | 2.37 (0, 14) | 2.30 (0, 14) | 2.33 (0, 25) | 2.36 (0, 14) | 2.27 (0, 14) |
| karl08 | 2.25 (0, 40) | 2.17 (0, 40) | 2.45 (0, 25) | 2.23 (0, 40) | 2.46 (0, 25) | 2.44 (0, 25) |
| karl10 | 2.75 (0, 40) | 2.55 (0, 40) | 2.49 (0, 40) | 4.54 (11, 8) | 3.75 (12, 14) | 3.53 (11, 14) |
| karl17 | 2.99 (0, 40) | 2.52 (0, 40) | 2.35 (0, 40) | 4.81 (15, 4) | 3.52 (12, 14) | 2.47 (0, 25) |
| karl18 | 2.42 (0, 14) | 2.35 (0, 14) | 2.30 (0, 14) | 2.25 (0, 14) | 2.42 (0, 8) | 2.39 (0, 8) |
| karl20 | 3.94 (0, 40) | 3.64 (0, 40) | 3.18 (3, 40) | 7.35 (11, 4) | 6.02 (13, 8) | 11.56 (15, 4) |
| karl23 | 3.98 (0, 40) | 3.04 (0, 40) | 6.20 (32, 14) | 13.14 (26, 14) | 11.89 (17, 4) | 14.54 (17, 4) |
| karl24 | 2.45 (0, 25) | 2.33 (0, 25) | 2.24 (0, 25) | 4.24 (10, 4) | 2.43 (0, 25) | 2.29 (0, 25) |
| patient_1 | 2.93 (0, 40) | 4.57 (20, 40) | 3.78 (10, 40) | 11.37 (11, 4) | 7.52 (13, 4) | 12.57 (46, 14) |
| patient_3 | 2.67 (0, 40) | 2.59 (0, 40) | 2.54 (0, 25) | 6.25 (12, 4) | 3.61 (12, 14) | 2.75 (23, 40) |
| patient_10 | 2.92 (0, 40) | 2.50 (0, 40) | 2.49 (0, 40) | 5.95 (10, 4) | 3.98 (12, 14) | 3.39 (11, 25) |

- **Without wall** the support lowers ASSD by ~0.3 mm and the rotation (median 11.0 → 8.4 → 6.1°; karl23 73 → 42 → 11°), takes 5 / 12 % of the load (mean p/E up ~5 / 10 %) and keeps the collapse matched. It brings Newton `maxit` failures (patient_1 at k 0.001; karl01, karl20, karl23, patient_1 at k 0.003), cause unknown (possibly the fixed reference normal at large local rotations).
- **Points > 5 mm outside the inflated lung without wall:** 218 / 162 / 152 over 14 patients at k 0 / 0.001 / 0.003 (karl04 21 / 4 / 0; karl23 34 / 27 / 37, up to 12–14 mm; patient_1 2 / 10 / 19).
- **With wall** the support helps the median and some patients a lot (k 0.003: karl02 6.57 → 2.71, karl17 4.81 → 2.47, karl24 4.24 → 2.29, patient_3 6.25 → 2.75) but makes others worse (karl01 3.55 → 6.27, karl20 7.35 → 11.56, karl23, patient_1). Penetration ≤ 0.6 mm, support share 2–8 % at k 0.001.
- karl06, karl08, karl18 stay at 2.2–2.4 mm in every variant.
- Failures with wall at k 0.001 (one at a time) are `unsettled` and `maxit`; `time` is only their consequence. Only karl06 / 08 / 18 / 24 converge, in < 1 min.

## 7. Wall failures: diagnosis

Cause found in the end: a **near-mechanism**. The small clamp and frictionless contact let the lung rotate / slide along the wall almost for free, and the outer rounds diverge. Fitted pressures need p/E 0.1–3, so limiting q is not an option.

**Fixed** (now part of the method, METHODOLOGY.md section 6):

| Problem | Cause | Fix |
|---|---|---|
| Newton failing on the wall | the VTK distance gradient jumps across edges / vertices, and every lung node starts on a wall vertex | interpolated vertex normal (modest gain) |
| Indefinite contact tangent, penetration 0.4–2.3 mm | negative centre weight (−27/48) of the face quadrature | `nodal` quadrature: 0.04–0.25 mm |
| Unsettled states accepted (max\|U\| 203 mm) | the round loop accepted the state after `wall_max_updates` | unsettled = failure |
| False "unsettled" | the settle measure moved with the normal far from the wall | gap error over points near the wall |
| Large load steps diverging | points slide far along the tangent-plane linearisation | `adaptive_steps` |
| Warm start losing its load, trials restarting from rejected states | `set_regions` cleared the last load | load path on face pressures, re-anchoring to the best state |
| Slow fallback | a failed first solve switched the Jacobian to finite differences | the level stops |
| Unreachable targets (up to 20 mm beyond the wall) | rigid alignment of the target | no alignment |
| A settled state was not a fixed point: steps of relative size 1e-6 failing | every warm start re-linearised, out of equilibrium | keep the equilibrium linearisation |

**Hypotheses checked and rejected** (karl04 wall, k 0.001, one at a time):

- *Time limit:* `max_solve_s` 300 gives a bit-identical result to 120 (ASSD 5.58 mm, K = 14, 22 failed; 97 vs 44 min). Converged solves take ≤ 2.6 s, failed ones never converge, so ~20 s would do (karl04 ~44 → ~10 min).
- *Too high pressures:* q bound 2 is worse (ASSD 6.79, stuck at K = 4) and still fails.
- *Crushed elements:* J reaches 0.086 under the regions at p/E ≥ 2.5 (also without wall: 0.04–0.08 on karl04, karl23, patient_1; median J ~0.5), but the failures are almost all `unsettled`, with no inverted element.
- *Parallel slowdown:* rerun one at a time, the failures remain.

**After the equilibrium-linearisation fix:** the karl04 fit (`fit_sym_k0.001_fix`, interrupted at K = 25) still had 11 failed solves in 4 min, ASSD 5.88. `wall_diagnose.py --from-fit` on karl04: rounds per increment 3 → 2 up to 55 % of the load; from 60 % they still drift (gap error 0.8 → 5.2 mm), 65 % fails. **Remaining cause: points in corners of the wall.** Few points, always the same, 90–160 mm from the clamp: the most posterior ones at mid-height (paravertebral gutter, sliding 19–24 mm tangentially) and one at the base where the normal jumps 76°. With one tangent plane per point and round, a point in a corner goes through the other face, the next round takes that plane and the point goes back: the rounds alternate.

**Options** (parked by the user on 2026-11-02): smoothing only the wall copy in `fem_setup` (preferred), two-plane contact, anatomical clamp (hilum + pulmonary ligament). Rejected: accepting a state within a penetration tolerance (4–5 mm here, too much); Coulomb friction (lubricated pleura, path-dependent solution, noisy objective, non-smooth tangent).

### 7b. Wall as a smooth field (`wall_update: "potential"`), local test only (2026-11-16)

Not a server result: karl04 (`_wall` setup, 1355 nodes, 6777 tets) on the Mac with the numpy test core (`tests/numpy_core.py`, same Neo-Hookean model, ν 0.40) and a wall field built in numpy on a coarse grid (4 mm, σ 3 mm, tolerance 5 mm; the server default is 1.5 mm). Load = uniform p/E + ap gradient γ (h − h̄), **cold start from the reference with the whole load** (no continuation), `adaptive_steps`.

| Load | q0 | ap slope (p/E over the lung) | Result | Volume | Points in contact | Max gap beyond the margin | Newton runs / iterations |
|---|---|---|---|---|---|---|---|
| γ of E 1.7 kPa | 0.30 | 0.30 | converged | 81 % | 100 | 0.15 mm | 3 / 53 |
| γ of E 1 kPa | 0.30 | 0.51 | converged | 79 % | 139 | 0.19 mm | 4 / 97 |
| γ of E 1 kPa | 0.50 | 0.51 | converged | 68 % | 103 | 0.18 mm | 6 / 135 |
| γ of E 0.5 kPa | 0.40 | 1.02 | converged | 69 % | 160 | 0.23 mm | 6 / 141 |

- No wall rounds, no failed path. With the outer rounds on the server, karl04 at E 1 kPa needed the continuation and still stopped at 0.75 of the gravity term (section 5b).
- Checks: wall tangent vs finite differences 1e-7 (336 nodes in contact), Jacobian with contact vs finite differences 3e-8 (with the outer rounds this check was meaningless).
- Newton takes ~20–25 iterations per run, close to `newton_maxit` 30: watch `fail_maxit` on the server.
- To confirm on the server with the torch core and the 1.5 mm grid (commands in NEXT.md at the time).

**Server, torch core, grid 1.5 mm, σ 3 mm (2026-11-16, `fit_gE1700_pot`: E 1.7 kPa, only q0 fitted, cold start, no continuation, `JOBS=4`).** The E 1 kPa runs (`fit_gE1000_pot`) are not analysed yet (logs not received).

| Patient | ASSD outer (5b) | ASSD potential | Solves (failed) | Fit time | Newton `maxit` inside solves | Beyond the margin: exact wall | smoothed field |
|---|---|---|---|---|---|---|---|
| karl01 | 5.76 | 5.58 | 4 (0) | 20 s | 0 | 54 points, max 2.35 mm | 44, max 0.09 mm |
| karl04 | 9.16 | 9.00 | 11 (0) | 50 s | 4 | 54 points, max 2.47 mm | 50, max 0.15 mm |
| karl20 | 13.87 | 13.18 | 6 (0) | 34 s | 1 | 15 points, max 2.42 mm | 11, max 0.10 mm |
| karl23 | 17.21 | 16.03 | 8 (0) | 38 s | 2 | 11 points, max 1.90 mm | 6, max 0.09 mm |

**E 1 kPa with the potential wall (`fit_gE1000_pot`, same settings): reached on all 4, no failed solve, no continuation.** With the outer rounds karl01 and karl04 could not reach it (section 5b).

| Patient | free slope (4b) | E 1.0 outer | E 1.0 potential | E 1.7 potential | Solves (failed) at E 1.0 | Time | p0 at E 1.0 |
|---|---|---|---|---|---|---|---|
| karl01 | 5.76 | not reached | 5.67 | **5.58** | 6 (0) | 0.3 min | 442 Pa |
| karl04 | 8.62 | not reached | **8.45** | 9.00 | 10 (0) | 0.6 min | 723 Pa |
| karl20 | 9.80 | 11.40 | **10.86** | 13.18 | 11 (0) | 0.9 min | 1031 Pa |
| karl23 | 14.24 | 15.52 | **14.81** | 16.03 | 13 (0) | 0.9 min | 900 Pa |

- The continuation (`gravity_prefit`, `gravity_bisect`) is not needed with the potential wall: every fit starts from rest with the whole gravity term.
- Newton reaches `newton_maxit` (30) inside some solves (1–8 runs per fit, more at E 1 kPa; recovered by the sub-steps, no failed solve): try 50.
- E 1 kPa is now better than 1.7 on 3 of these 4 (karl04 even better than its free-slope fit with the outer wall), so the common-E scan of section 5b has to be redone on all patients with the potential wall before fixing E: the earlier preference for 1.7 was partly an artefact of the wall solver.

- Jacobian with the wall vs finite differences (karl04, K = 4, q 0.35–0.65): max rel 8.7e-7, all 5 columns.
- Wall field (4 patients): built in 23–37 s; smoothed distance of the reference points median 0.3, range −1.5 .. +3.3 mm (the smoothed wall lies up to ~3 mm inside the true one at pointed parts, covered by the per-point margin); |∇φ̃| at the reference points 0.37–1.00 (below 1 at sharp corners, where the gap is under-measured); no target point beyond its margin.
- Cost of the smoothing: against the exact wall the points go up to ~2.4 mm beyond the 5 mm margin (0.3 mm with the outer rounds on karl04).

### 7c. Rewritten code (branch `refactoring_to_v2`, now `main`), local checks only (2026-11-16)

karl04 on the Mac with the numpy test core and a 4 mm wall grid (`tests/test_steps.py`); the server runs of the new steps are still to do (NEXT.md).

| Check | Result |
|---|---|
| New `fit`, default physics (gravity supine, E 1.7 kPa, q0 fitted) | ASSD 9.00 mm, p0 1283 Pa, collapse 45 %, 11 solves, 0 failed: the same as the previous code on the server with torch (9.00 mm, 1282 Pa, 11 solves) |
| Fit of (q0, E) on a synthetic target (forward run at q0 0.35, E 1200 Pa; start 0.5, 2500) | q0 0.3500, E 1200 Pa, ASSD 0.0004 mm, 16 solves |
| Forward to a volume ratio 0.80 | q0 0.310 (p0 527 Pa) in 3 solves |
| Regions [1, 4] on top of gravity (diagnostic) | ASSD 9.00 → 7.63 mm with 4 regions, 21 solves, 0 failed |
| Regions [1, 4] alone, no gravity (the old regions fit) | ASSD 7.87 mm, 17 solves, 0 failed |
| Free ap slope, no gravity (the old gradient fit) | ASSD 8.57 mm, 19 solves, 0 failed (old code on the server, outer wall: 8.62) |
| si slope on top of gravity, ν fitted in [0.2, 0.45] | ASSD 8.53 mm, 18 solves, 0 failed; ν goes to its lower bound 0.2 (q0 0.27): ν trades with q0 for the volume, to look at on the server |
| Body force (supine → left lateral) | resultant = weight along the collapse position; Jacobian column vs FD 1e-7 |

**Server, torch core (2026-11-16, karl04, `runs/v2_check`):** the rewritten `fit` reproduces the previous code evaluation by evaluation (same mean / rms at every solve: 9.716 / 14.856, 8.620 / 13.011, ... 8.844 / 12.774): ASSD 9.001 mm, p0 1283 Pa, 11 solves, 0 failed, 39 s. `check_jacobian.py` with the smooth-field wall: core columns (4 bands + ν) vs finite differences max 2.6e-8, load-model column (q0) 2.2e-9. Wall field added to 8 more setups (16–28 s each, no target point beyond its margin). Still to run: forward, lateral position, regions, `geometry` / `fem_setup` from scratch (REWRITE_PLAN.md, "Status", steps 4–7).

### 7d. pyvista removed; Netgen vs gmsh volume mesh (Mac, env `lungct`, 2026-11-18)

**pyvista → plain VTK (`eurelaps_lung/vtk_mesh.py`).** `check_inputs` → `geometry` → `hilum` → `fem_setup` run with the previous code (pyvista 0.49) and the new one (VTK 9.7 only; pyacvd 0.5 still gets a pyvista wrap), on the 16 patients of `Input_Data/`: every output file (`*_mesh.vtp`, `hilum_anchor.mrk.json`, `hilum/rings.vtp`, `checks/*`, `fem/setup/problem.npz`, `reference.vtp`, `target.vtp`, `volume.vtu`, the JSON summaries) has the same points, cells and data arrays, difference 0, on 16 / 16 patients. One difference found and fixed: karl19's `checks/inflated_check.vtp` kept Slicer's `Normals` array (the inflated lung has extra pieces; the old code rebuilt the largest piece without arrays).

**Netgen (`netgen-mesher` 6.2, LGPL-2.1) as the volume mesher**, on the gmsh `fem_setup` surface of 14 patients (all but patient_3 / patient_10, not yet set up at the time): Netgen keeps the surface exactly on 14 / 14 (no point moved, boundary faces = the surface triangles), < 1.5 s each. Settings: `maxh` 10 mm, `optsteps3d` 10 (with the default 3 steps, `maxh` 10 left slivers on karl04: min dihedral 7.6°, radius ratio 0.035). Node counts close to gmsh's (`MeshSizeMax` 14): −9 % (patient_1) to +20 % (karl18). Quality better on every patient:

| | gmsh (14 patients) | Netgen |
|---|---|---|
| min dihedral angle | 13.3–15.2° | 20.5–30.3° |
| 1st percentile dihedral | 27–31° | 45–46° |
| max dihedral | 165–170° | 151–165° |
| radius ratio min / mean | 0.17–0.31 / 0.78–0.81 | 0.34–0.54 / 0.86–0.88 |

**Effect on the collapse** (numpy test core, config physics, E from the collapse rule; gmsh run at the real volume ratio, Netgen and a fine Netgen mesh, `maxh` 5 mm, at the same q0 and E). Distance of the surface displacement from the fine mesh's:

| Patient | nodes gmsh / Netgen / fine | mean |U| [mm] | gmsh vs fine mean / max [mm] | Netgen vs fine mean / max [mm] | volume ratio gmsh / Netgen / fine |
|---|---|---|---|---|---|
| karl18 | 766 / 922 / 4348 | 18.8 | 1.10 / 4.27 | 0.67 / 2.58 | 0.696 / 0.694 / 0.691 |
| karl01 | 733 / 735 / 3355 | 18.3 | 1.05 / 2.36 | 0.89 / 1.98 | 0.746 / 0.746 / 0.743 |
| patient_1 | 840 / 767 / 3523 | 43.7 | 2.14 / 7.57 | 1.89 / 4.61 | 0.415 / 0.413 / 0.405 |
| karl04 | 1356 / 1199 / 7233 | 38.3 | 1.29 / 4.98 | 1.27 / 5.04 | 0.487 / 0.487 / 0.481 |

- Netgen is closer to the fine mesh than gmsh on karl18, karl01, patient_1 (mean −12 to −40 %, max −16 to −40 %) and as close on karl04 (mean 1.27 vs 1.29, max 5.04 vs 4.98 mm; karl04 equal), with fewer or about as many nodes; gmsh vs Netgen on karl04 0.39 / 2.09 mm. ASSD against the real collapsed lung changes by ≤ 0.14 mm.
- **Both production meshes are not mesh-converged:** 1–2 mm mean, up to 4–8 mm max against the fine mesh (P1 tetrahedra are too stiff at this size; the fine mesh collapses ~0.5–1 % more at the same load). Not a Netgen / gmsh question; to keep in mind for the GNN data and the calibration (E and q0 absorb part of it).

**Cohort fits on the server** (torch, `main_calibrate.py --fit E`, 16 patients, gmsh vs Netgen `fem_setup`, same geometry and hilum, 2026-11-18):

| Patient | E gmsh / Netgen [Pa] | q0 gmsh / Netgen | ASSD gmsh / Netgen [mm] |
|---|---|---|---|
| karl01 | 1243 / 1273 | 0.242 / 0.243 | 5.51 / 5.50 |
| karl02 | 942 / 953 | 0.398 / 0.398 | 5.13 / 5.15 |
| karl04 | 539 / 538 | 0.377 / 0.377 | 8.37 / 8.39 |
| karl06 | 1688 / 1709 | 0.187 / 0.186 | 4.82 / 4.83 |
| karl08 | 2097 / 2160 | 0.236 / 0.235 | 6.40 / 6.36 |
| karl10 | 15741 / 15741 (upper bound) | 0.465 / 0.466 | 10.31 / 10.28 |
| karl17 | 1200 / 1260 | 0.186 / 0.186 | 5.98 / 6.02 |
| karl18 | 15998 / 16000 (upper bound) | 0.297 / 0.296 | 5.84 / 5.89 |
| karl19 | 603 / 636 | 0.660 / 0.656 | 8.77 / 8.85 |
| karl20 | 356 / 367 | 0.548 / 0.553 | 8.02 / 8.02 |
| karl23 | 160 / 160 (lower bound) | 0.485 / 0.396 | 9.18 / 8.70 |
| karl24 | 2979 / 3030 | 0.212 / 0.212 | 5.49 / 5.50 |
| patient_1 | 547 / 616 | 0.530 / 0.510 | 11.79 / 11.81 |
| patient_10 | 521 / 530 | 0.310 / 0.311 | 6.05 / 6.02 |
| patient_2 | 325 / 345 | 0.902 / 0.878 | 9.51 / 9.57 |
| patient_3 | 1286 / 1301 | 0.349 / 0.351 | 7.50 / 7.52 |

- ASSD equal: |difference| ≤ 0.08 mm on 15 / 16; karl23 9.18 → 8.70 mm, but its E is at the lower bound on both meshes (q0 0.485 vs 0.396: a different end point of an ill-posed fit, not a mesh effect).
- q0 equal (≤ 0.005) except at the bound (karl23) and on the two largest collapses (patient_1 −0.020, patient_2 −0.024).
- **E systematically a little higher with Netgen**: ratio Netgen / gmsh on the 13 patients inside the bounds 0.998–1.126, median 1.024; the largest on the large collapses (patient_1 +13 %, patient_2 +6 %, karl19 +5 %, karl17 +5 %). Consistent with the fine-mesh test: the coarser / worse-shaped gmsh mesh is stiffer, so the fit needs a lower E for the same collapse; the Netgen E is a bit closer to the mesh-converged value. The same 3 patients are at the bounds on both meshes.
- The rule fitted on Netgen would therefore have E ~2 % higher at the same collapse %; since the forward run uses the same mesh, the prediction should not change (leave-one-out to confirm).

**Rule and leave-one-out** (`calibration/E_gmsh.json`, `E_netgen.json`; runs `loo_gmsh`, `loo_netgen`; same 13 patients in the rule, same 3 left out):

| | gmsh | Netgen |
|---|---|---|
| rule log10 E = a + b · collapse % | 3.5366, −0.013178 | 3.5380, −0.012883 |
| residual sd (log10) | 0.157 | 0.158 |
| E at 25 / 50 / 75 % [Pa] | 1611 / 755 / 353 | 1644 / 783 / 373 (+2 / +4 / +6 %) |
| slope error, rms log10 | 0.172 (×1.49) | 0.172 (×1.49) |
| ASSD fit median / mean [mm] | 6.40 / 7.18 | 6.36 / 7.19 |
| ASSD leave-one-out median / mean [mm] | 6.48 / 7.39 | 6.45 / 7.38 |
| LOO − fit median / mean / max [mm] | +0.09 / +0.21 / +0.80 | +0.09 / +0.19 / +0.78 |

- Per patient the leave-one-out ASSD differs by ≤ 0.12 mm between the meshes (karl18), ≤ 0.07 mm on the 13 in bounds; karl23 (E at the bound) 14.03 vs 13.92 mm.
- **Conclusion: Netgen and gmsh are equivalent for fit, rule and prediction.** The only difference is the ~2–6 % higher E of the Netgen rule (stiffer gmsh mesh), which the prediction absorbs since each rule is used with its own mesh. The previous built-in rule (3.5332, −0.013455, `fitE_nu30` on the gmsh setups) is close to `E_gmsh.json`.
- **Decided (user, 2026-11-18): Netgen is the only volume mesher, gmsh removed from the code; the built-in E rule is `E_netgen.json` (3.5380, −0.012883).** Netgen is deterministic run to run but sensitive to the last digits of the input: on karl04 the surface points of `fem_setup` (from the ACVD mesh) and the same points read back from the gmsh `problem.npz` (differences 5e-13 mm) give 1194 and 1199 nodes. The setups made with the package (server `FEM_v2_netgen_*`) use the former, as a new `fem_setup` does.


**A thin fold Netgen does not fill** (2026-12-09, Slicer extension on the Mac, karl01's left lung exported from its segmentation, fast model). The ACVD remesh: 480 clusters not watertight, 470 watertight but with a fold at the lung base (costophrenic sulcus: two faces at 162° between their normals, a wedge a few mm thin): Netgen left the wedge without tetrahedra and changed 9 surface triangles into 3, so `fem_setup` stopped ("Netgen changed the surface triangulation, 930 boundary faces, 936 surface triangles"). Reproduced in the cloud with the same exported surface (not a Mac issue; karl01's `lung_left.vtk` file remeshes without the fold). The fold also inflated the volume (2126.9 mL against 2082.6 without it). Fix: the geometry step tries the inflated lung's volume mesh (Netgen, maxh 10, < 1 s) and retries with 2 % fewer clusters, as for a surface that is not watertight (`surface_mesh.netgen_problem`): 461 clusters, Netgen 716 nodes / 2700 tets. A surface that passes the first time is unchanged.

### 7e. The prediction path as in 3D Slicer; hilum on the inflated lung (Mac, env `lungct`, 2026-11-18)

**Prediction from the packaged defaults** (`eurelaps_lung.predict.run(predict.default_config() + karl04's surfaces, collapse="target", frames=4)`; real VTK, pyacvd, Netgen, the numpy test core instead of torch): geometry 3 s, hilum 9 s, fem_setup 27 s (Netgen 1194 nodes), collapse % of the collapsed lung 51.4 %, E 752 Pa from the rule, q0 0.428 in 1 solve, ASSD 8.83 mm (server, hilum on the collapsed lung: fit 8.39, leave-one-out 8.68), 5 frames; 97 s in all (the numpy core is slow: torch on the CPU is to be timed). `tests/test_predict.py`: the prediction modules import with torch, Warp, GetFEM, itk, scikit-learn, nvmath, pypardiso, pyvista, pyacvd, netgen blocked (it found `fem/load.py` → `regions.py` importing scikit-learn: now lazy).

**Hilum on the inflated vs the collapsed lung.** The cohort configs compute the hilum on the collapsed lung (`hilum.lung: "collapsed"`); a prediction has only the inflated one. `hilum` step on the inflated lung of the 16 local patients, distance of the hilum (and of the ring centres) from the collapsed-lung one:

| Hilum moves | Patients |
|---|---|
| 0–0.5 mm | karl01, karl08, karl10, karl19, karl24, patient_3, patient_10 |
| 1–3.6 mm | karl02 1.2, karl04 2.7, karl06 2.1, karl18 3.6, karl23 1.4, patient_1 3.6, patient_2 1.4 |
| 12.3 mm | karl20: the veins ring 42 mm away |
| 39.2 mm | karl17: the airways ring 116 mm away (a ring centre 76 mm from the hilum: the step warns "> 50 mm") |

- Single rings move more (airways 7.7 mm on karl04 and karl18, veins 8.7 mm on patient_1): the trees cross the inflated surface at another place than the collapsed one.
- The calibration (fits, rule, leave-one-out) used the collapsed-lung hilum, the prediction uses the inflated one: to be refitted on the server with `hilum.lung: "inflated"` (NEXT.md). The ring choice on the inflated lung needs a look on karl17 / karl20 (the Slicer extension shows the rings and the warning).

### 7f. The pressure from the collapse % (q0 rule), for the estimates before a run (Mac, 2026-11-18)

For the 3D Slicer extension (the user can drive a run by the collapse % or by the pressure p0, and sees the other one as an estimate before running), a second rule on the same 13 Netgen fits as the E rule (`fitE_netgen`, E inside its bounds; q0 from the table of 7d, the collapse % of each patient's collapsed lung from the local summaries):

| | value |
|---|---|
| log₁₀ q0 = a + b × collapse % | a −0.9351, b 0.010662 |
| r (log₁₀ q0 against the collapse %) | 0.964 |
| residual sd | 0.053 log₁₀ (× 1.13) |
| linear q0 = a + b × c (for comparison) | −0.0632 + 0.010169 c, r 0.964, sd 0.058 |
| p0 = q0 × E with both rules | 258–356 Pa over the 13 patients (fitted median 314 Pa) |

- As in section 5: q0 follows the collapse %, p0 hardly does (with both rules p0 goes from ~400 Pa at 0 % to ~250 Pa at 95 %). So with E tied to the collapse % by its rule, p0 cannot drive the collapse; driven by p0, E must be given and the collapse % is estimated from q0 = p0 / E.
- In the package (0.1.1): the q0 rule is part of every rule file (`calibration.fit_q0_rule`, written by `main_calibrate.py`), the default in `eurelaps_lung/data/rules.json`; `predict.estimate()` gives the estimates; the run itself still searches q0 (collapse % given) or takes p0.
- Checks: karl01 in Slicer, p0 330 Pa and E 1300 Pa: estimate 31.9 %, run 29.1 %; karl04 (`tests/test_predict.py`, numpy core), p0 300 Pa and E 1300 Pa: estimate 28.0 %, run 29.6 %.

### 7g. Campaign v3: recalibration with the inflated hilum and the compression barrier (server, 2026-12-02)

`FEM_v3_{HD,CZ}`, everything rebuilt by the pipeline: `ct` (server CTs in `raw/`, read with itk: density and LAA% equal to the Mac values on all 16), `check_inputs` → `fem_setup` (Netgen; karl04 1185 volume nodes), then `main_calibrate.py --fit E` (fits → rule → leave-one-out). Runs: `fitE` / `loo` with `physics.barrier={"phi": "ct"}` (onset 0.1), `fitE_nobar` / `loo_nobar` without (`--set physics.barrier=null`). Rule files `calibration/E_v3.json`, `E_v3_nobar.json`. Reference: `E_netgen` / `loo_netgen` (7d: collapsed-lung hilum, no barrier). Table of all the v3 runs (fits, leave-one-outs, C3 of 7i): `analysis/runs_v3.csv` (`scripts/summarize_runs.py` on `FEM_v3_HD` + `FEM_v3_CZ`, 2026-12-09); the calibrated model is `fitE_on003` / `loo_on003` (`fitE` / `loo` = onset 0.1, `*_nobar` = no barrier; `loo` has no patient_2, which failed with onset 0.1).

| | v2 Netgen | v3, no barrier | v3, barrier |
|---|---|---|---|
| rule log₁₀ E = a + b × collapse % | 3.5380, −0.012883 | 3.4518, −0.011134 | 3.5646, −0.014643 |
| E at 25 / 50 / 75 % [Pa] | 1644 / 783 / 373 | 1492 / 785 / 413 | 1585 / 678 / 290 |
| residual sd / slope error rms (log₁₀) | 0.158 / 0.172 | 0.183 / 0.198 | 0.194 / 0.215 |
| q0 rule a, b | −0.9351, 0.010662 | −0.9754, 0.011288 | −1.0132, 0.012348 |
| patients in the rule (collapse range) | 13 (23–86 %) | 13 (23–86 %) | 12 (23–65 %): patient_2 at the E bound |
| ASSD fit median / mean [mm] | 6.36 / 7.19 | 6.36 / 7.16 | 6.23 / 6.90 (12) |
| LOO − fit median / mean / max [mm] | +0.09 / +0.19 / +0.78 | +0.07 / +0.18 / +0.69 (karl02) | +0.20 / +0.29 / +1.13 (karl02); patient_2 failed |

Per patient, ASSD of the fit [mm], no barrier → barrier (the others within 0.1 mm): karl19 8.85 → 7.97, karl23 8.36 → 7.18 (E at the bound in both), karl20 8.04 → 7.95, patient_2 9.29 → 9.84.

- **Inflated hilum (v2 → v3 no barrier): small cost.** Leave-one-out as good (+0.07 median); E at 50 % unchanged (785 Pa). The rule is more scattered mainly through karl17: fitted slope 0.707 against ~0.26 at the same collapse (leave-one-out +0.47 mm, was −0.08). Its inflated-lung hilum is wrong: ring centres at 76 mm (airways) and 57 mm (veins) from the hilum (the step warns), the hilum moves 39 mm (7e).
- **Barrier: real gain where the collapse is locally strong** (karl19 −0.9 mm, karl23 −1.2 mm: without it parts of the lung compress beyond the tissue limit), **but with onset 0.1 it breaks patient_2**: fit at E 160 Pa (bound), q0 1.38, mean J 0.160 against the observed 0.137 (φ 0.114), 95.5 % of the volume inside the barrier zone (J < φ + 0.1 = 0.214), mean density 749 kg/m³; the forward run stops at volume 0.160 (q0 1.38) and the leave-one-out fails. The CT agrees with the observed volume (collapsed density 868 kg/m³ → J 0.138, LAA 0 %): the limit is right, the transition zone is too wide. Next: onset 0.03 on patient_2, karl19, karl23 (NEXT.md).
- The same three patients at the E bound as before (karl10, karl18, karl23): leave-one-out +1.6 to +6.0 mm with either setting.

**Barrier onset 0.03** (`fitE_on003`, `physics.barrier={"phi": "ct", "onset": 0.03}`, the three patients where the barrier acts). ASSD fit [mm], E [Pa], J_min:

| | no barrier | onset 0.1 | onset 0.03 |
|---|---|---|---|
| patient_2 | 9.29, E 333, J_min 0.015 | 9.84, E 160 (bound), 0.124, 95.5 % of the volume active | 9.92, E 241 (inside), 0.116, 61.0 % active |
| karl19 | 8.85, E 636, 0.027 | 7.97, E 318, 0.116, 58.8 % | 8.24, E 432, 0.097, 46.2 % |
| karl23 | 8.36, E 160 (bound), 0.032 | 7.18, E 160, 0.234, 22.5 % | 7.34, E 160, 0.222, 17.2 % |

- Without the barrier the fits compress elements to 1.5–3 % of their volume (φ 0.09–0.11): patient_2's better ASSD without it rests on impossible compressions.
- patient_2 costs ~0.6 mm with either onset: the CT puts it almost entirely at the tissue limit (868 kg/m³), so the model must compress it nearly uniformly (to check on the J map of the fit).
- Onset 0.03 keeps patient_2 inside the E bounds (the rule covers 23–86 % again) at 0.16–0.27 mm on karl19 / karl23; Newton converges with the narrower zone. Proposed for the calibration (user to decide): `main_calibrate.py ... --fit-run fitE_on003 --loo-run loo_on003 --set 'physics.barrier={"phi": "ct", "onset": 0.03}'`.

**Calibration with onset 0.03** (user, 2026-12-02: onset 0.03 in the configs; `fitE_on003` / `loo_on003`, `calibration/E_v3_on003.json`; the first leave-one-out of patient_2 stopped at volume 0.144 for 0.137 in 15 solves, `forward.find_q0` fixed, leave-one-out rerun with `--skip-fit`):

| | v2 Netgen | v3, no barrier | v3, barrier onset 0.1 | **v3, barrier onset 0.03** |
|---|---|---|---|---|
| rule log₁₀ E = a + b × collapse % | 3.5380, −0.012883 | 3.4518, −0.011134 | 3.5646, −0.014643 | **3.5183, −0.013229** |
| E at 25 / 50 / 75 % [Pa] | 1644 / 783 / 373 | 1492 / 785 / 413 | 1585 / 678 / 290 | 1540 / 719 / 336 |
| residual sd / slope error rms (log₁₀) | 0.158 / 0.172 | 0.183 / 0.198 | 0.194 / 0.215 | 0.180 / 0.195 |
| q0 rule a, b | −0.9351, 0.010662 | −0.9754, 0.011288 | −1.0132, 0.012348 | −0.9676, 0.011076 |
| patients in the rule (collapse range) | 13 (23–86 %) | 13 (23–86 %) | 12 (23–65 %) | 13 (23–86 %) |
| ASSD fit median / mean [mm] | 6.36 / 7.19 | 6.36 / 7.16 | 6.23 / 6.90 (12) | 6.36 / 7.15 |
| ASSD leave-one-out median / mean [mm] | 6.45 / 7.38 | 6.57 / 7.33 | 6.56 / 7.19 (12) | 6.58 / 7.38 |
| LOO − fit median / mean / max [mm] | +0.09 / +0.19 / +0.78 | +0.07 / +0.18 / +0.69 | +0.20 / +0.29 / +1.13 | +0.12 / +0.23 / +0.95 (karl02) |
| leave-one-out failures | 0 | 0 | patient_2 | 0 |

- All 16 leave-one-out predictions converge; patient_2 85.9 % for 86.3 %, ASSD 9.93 vs 9.92 of its fit. The three at the E bound as before: karl10 +1.74, karl18 +2.31, karl23 +6.03 mm.
- Against v2 (collapsed-lung hilum, no barrier) the prediction costs the same on the mean (7.38 mm) and ~0.1 mm on the median; the rule is a little more scattered (sd 0.180 vs 0.158), mostly through karl17's hilum. In exchange the model respects the compression limit (J_min 0.10–0.12 on the patients where it acts, 0.015–0.03 without it) and uses the hilum the prediction can compute.
- Candidate for the built-in rule (NEXT.md): `calibration/E_v3_on003.json`.

### 7h. The prediction path from an empty folder (server, karl04, 2026-12-03)

`main_predict.py --config configs/karl04.json --collapse 51.4 --set output_dir=<new> inputs.collapsed=null` (1a), and `predict.run` on `predict.default_config()` + karl04's surfaces, as the Slicer extension does (1b, torch CPU + SuperLU).

- 1a: ct → geometry → hilum → fem_setup → collapse → 30-frame sequence by itself in 2 min (GPU); same Netgen mesh as `FEM_v3` (1185 nodes, 5393 tets, 5365.6 mL); collapse 51.1 % in 3 solves (E 1360 Pa of the config: no `--params`).
- **CT mode.** Without the collapsed lung the `ct` step reads the CT as one of the inflated lung; the cohort CTs are pneumothorax CTs, so it measured the pleural air inside the cavity: LAA%-950 64.8 % (7.3 % on the contralateral lung), density 89 kg/m³ (85), φ 0.435 instead of 0.12. Not an error of the mode (a preoperative CT would be right) but silent: the step now warns above 40 % (`ct.INFLATED_LAA_WARN`), and the Slicer tooltip says to give the collapsed lung with a pneumothorax CT. The inflated mode has not been checked on a real preoperative CT (none in the cohort).
- **torch on the server CPU** (1b): sign check 10.5 min (2 s on the GPU with the same model), then every solve stopped at `max_solve_s` 600 s; `find_q0` halved q0 13 times (2.5 h) before giving up. Now a solve out of time stops the run with a message. Cause not checked (likely torch threads against the container's CPU quota); the time that matters is in Slicer on a desktop (NEXT.md).

### 7i. C3: collapse at the surgical pressure, 12 mmHg (server, 2026-12-03)

`main_predict.py --p0 1600 --E 700 | 1200 | 2000`, supine and lateral decubitus with the operated side up (`left_lateral` for karl04 / karl06 / karl08, right lungs; `right_lateral` for patient_2), turned with the lung inflated (`gravity.turn` "inflated", 0.3.1), `FEM_v3` setups and CT values, barrier onset 0.03. 24 runs, all converged in one solve. dE = mean distance of the surface nodes from the E 1200 run of the same position; ASSD against the collapsed lung of the CT (a pneumothorax, not 12 mmHg: indicative only, supine).

| patient (φ; CT collapse) | position | collapse % E 700 / 1200 / 2000 | J mean at E 1200 | volume in the barrier zone | dE E 700 / 2000 [mm] | ASSD E 1200 [mm] |
|---|---|---|---|---|---|---|
| karl04 (0.120; 51 %) | supine | 85.8 / 84.7 / 80.8 | 0.153 | 88 / 81 / 42 % | 5.6 / 8.0 | 25.9 |
| | lateral | 85.9 / 84.8 / 80.5 | 0.152 | 89 / 81 / 43 % | 3.7 / 7.4 | 27.9 |
| karl06 (0.288; 23 %) | supine | 70.0 / 69.7 / 68.7 | 0.303 | 92 / 91 / 83 % | 4.1 / 3.7 | 17.0 |
| | lateral | 70.1 / 69.7 / 68.8 | 0.303 | 92 / 90 / 84 % | 3.3 / 2.5 | 17.0 |
| karl08 (0.523; 28 %) | supine | 46.4 / 46.1 / 45.5 | 0.539 | 90 / 89 / 85 % | 3.9 / 3.3 | 9.7 |
| | lateral | 46.6 / 46.4 / 45.8 | 0.536 | 92 / 91 / 87 % | 2.1 / 1.8 | 11.1 |
| patient_2 (0.114; 86 %) | supine | 87.3 / 86.7 / 84.5 | 0.133 | 95 / 91 / 67 % | 4.9 / 6.5 | 13.6 |
| | lateral | 87.5 / 86.9 / 84.6 | 0.131 | 95 / 91 / 68 % | 3.3 / 6.0 | 22.4 |

- **At 12 mmHg the lung goes to the compression limit:** J mean = φ + 0.01–0.07, J min = φ + 0.001–0.011, 80–95 % of the volume in the barrier zone (42–68 % at E 2000 on karl04 / patient_2). The final volume is set by φ, i.e. by the CT density and the emphysema reading, not by E: karl08 (emphysema, φ 0.52) stops at 46 %, karl04 / patient_2 (φ 0.11–0.12) at 85–87 %.
- **The collapse % hardly depends on E:** 0.6–1.3 points over E 700–2000 on karl06 / karl08, 2.4–3 on patient_2, 5 on karl04 (the most room to compress: φ low, observed collapse only 51 %).
- **The shape depends on E by 2–8 mm** (dE), the order of the model's error (5–12 mm): more than the 1–2 mm hoped for "one E is enough". A fixed E (~1.2 kPa) gives the collapse % but carries a few mm on the shape. The rule's E at 85 % collapse (~240 Pa) is below the range tried.
- **Lateral vs supine, turned inflated:** same collapse % (within 0.3 points), shapes close to the supine ones (ASSD vs the supine CT +0 to +2 mm, patient_2 +9 mm). With the previous model (turned while collapsing, body force) patient_2 failed at E 700 and 1200 (path at the minimum load step) and karl04 lateral moved 12 mm with E; the first runs of this table were made with it before 0.3.1.
- The forward now logs the failed Newton runs by reason when a solve fails (they were not reported).

### 7j. float32 assembly (`solver.dtype`, server GPU, 2026-12-09, `scripts/compare_precision.py --from-fit fitE_on003 --device cuda`)

Goal: fits and leave-one-outs on a Mac (Apple GPU, mps, float32 only). Only the torch assembly is float32; Newton, wall field, barrier and the sparse solve stay float64. One forward from rest at the `fitE_on003` load, float64 (tol 1e-7) vs float32:

| patient | newton_tol | max / mean surface diff mm | Jacobian rel diff | iterations (float64 ref) | solve s (ref) |
|---|---|---|---|---|---|
| karl04 | 1e-6 | 1.0e-5 / 2.0e-6 | 4.7e-7 | 89 (100) | 8.5 (10.6) |
| karl04 | 1e-4 | 1.5e-3 / 9.7e-5 | 3.8e-4 | 105 | 10.8 |
| patient_2 | 1e-6 | 4.6e-5 / 1.1e-5 | 3.0e-6 | 533 (524) | 62.0 (67.5) |
| patient_2 | 1e-4 | 3.0e-3 / 5.7e-4 | 5.4e-4 | 249 | 28.7 |
| karl08 | 1e-6 | 8.3e-6 / 1.9e-6 | 3.0e-7 | 31 (33) | 2.7 (3.5) |
| karl08 | 1e-4 | 1.2e-2 / 4.6e-4 | 7.4e-4 | 26 | 2.5 |

- **Accuracy is not the issue:** at tol 1e-6 the surface is within 5e-5 mm of float64 and the Jacobian within 3e-6; volume ratio equal to 6 digits. The float32 residual floors at |R|_1 0.05–0.7 (float64: < 1e-5), but Newton converges on the step criterion (|dU|_1/|U|_1 reaches ~1e-7 as in float64). Proposed: `newton_tol` 1e-6 with float32.
- **No speed-up on the server GPU:** time per assembly about the same (karl04 74 vs 63 ms); `assembly_s` also counts the host numpy work (`_csr`, the smooth-field wall, the barrier, the copy to the host), which float32 does not touch.
- Fewer iterations at tol 1e-4 on patient_2 (249 vs 524, fewer `fail_maxit` load steps): a looser tolerance, not the precision; the same would hold in float64 (not tested).
- torch 2.6 `jacfwd(grad(W))` returns float64 from float32 (the forward mode over the backward of `J - 1.0`); `jacrev(grad)` / `hessian` keep float32: the float32 tangent uses `hessian`.
- **On the Mac** (Apple M2, env `lungfem`, 2026-12-10, karl04, same load; 3438 free dofs): float64 CPU 23.4 s (145 iterations, 666 assemblies, 17.9 ms each: torch 8.5 s, csr 0.7, wall 1.2, barrier 1.6; **SuperLU 11.3 s**), float32 mps 15.1 s (103 iterations, 18.2 ms per assembly: mps no faster than the CPU at this size; max diff 1.2e-5 mm). The time is half SuperLU (72 ms per factorisation, fill 11.5×; `permc_spec` COLAMD is already the fastest: MMD_AT_PLUS_A 102, MMD_ATA 112 ms; a Jacobian's 904 right-hand sides 0.54 s) and a third the torch assembly on the CPU. The Mac's fits are slow from the sparse LU and the iteration count, not from the missing GPU. The tangent is unsymmetric only through the follower pressure (rel 3e-4).
- **No GPU linear solver on the Mac:** no sparse direct solver runs on the Apple GPU (Metal has dense LU / Cholesky in float32 only; Accelerate's sparse solvers are CPU). Dense float32 LU on mps (`torch.linalg.lu_factor`, karl04 tangent, cond ~2e4): 91 ms with the copy, vs SuperLU float64 65 ms; error 3e-6, 2e-14 after 3 float64 refinements. Not faster at 3.4k dofs.
- **Sparse LU on the Mac** (karl04 tangent, 3438 dofs, M2, 2026-12-10; factorisation + one solve / the 904 right-hand sides of a Jacobian; error vs SuperLU): SuperLU COLAMD (now) 65 ms / 483 ms; SuperLU `permc_spec` MMD_AT_PLUS_A 92 / 439; SuperLU `SymmetricMode` + MMD_AT_PLUS_A + `diag_pivot_thresh` 0–0.01: **48 ms** / 326 ms, 2e-14; **UMFPACK** (scikit-umfpack 0.4.2, SuiteSparse 7.10, conda-forge): **25 ms**, 2e-14, but its solve is one right-hand side at a time: 2650 ms for a Jacobian. Reusing UMFPACK's symbolic factorisation: 23 ms. Best: UMFPACK for the Newton solves, SuperLU for the Jacobian.
- **UMFPACK in 3D Slicer:** scikit-umfpack has no wheels on PyPI (any platform); cvxopt has (Mac arm64 / x86, Windows, Linux) with UMFPACK inside: 39 ms with the conversion to its sparse format, 2800 ms for 904 right-hand sides. Both are GPL (UMFPACK GPL-2+, cvxopt GPL-3), the licence Netgen was chosen to avoid (7d): not for the extension.
- **Alternatives with wheels and a permissive licence** (same matrix): KLU (`pyklu`, LGPL) 92 ms (Jacobian 189 ms); QDLDL (Apache) on the symmetric part + refinement with the true tangent 72 ms and stuck at 4e-9 after 20 refinements. MUMPS, CHOLMOD, PETSc: no wheels. SuperLU symmetric stays the portable choice.
- **The standard on the M2** (full forward from rest, karl04, `fitE_on003` load; timings noisy, tests running alongside): auto = mps float32 umfpack 17.6 s (165 iterations); before (cpu float64 scipy) 21.4 s (145); cpu float64 superlu_sym 14.8 s (105, 1.1e-8 mm from before); cpu float64 umfpack 11.4 s (99); mps float32 superlu_sym 13.7 s (105); cpu float32 umfpack 8.0 s (81). Per linear solve umfpack 32 ms, superlu_sym 56–59, scipy 72; per assembly mps no faster than the cpu. The iteration count (the adaptive load path) moves the totals as much as the solver.
- **Modified Newton (`newton_reuse`, from Domenico Riggio's branch) on the fast model** (M2, karl04 from rest, run one at a time; diff vs cpu float64 scipy): umfpack no reuse 8.7 s (99 iterations, 0 `fail_maxit`, 1e-8 mm); r 0.8 cap 4 12.0 s (188 iterations, 70 reused, 1 maxit, 2e-7 mm); r 0.8 no cap 16.1 s (274, 120 reused, 2 maxit, **2e-4 mm**: the step criterion with a stale tangent); r 0.5 cap 4 17.9 s; superlu_sym 11.5 s vs 14.7 (r 0.8 cap 4); mps f32 umfpack 13.8 vs 13.4 s. **At 3.4k dofs it does not pay:** a factorisation (25–60 ms) costs about one assembly, while the reused iterations converge linearly, add line-search assemblies and `fail_maxit` (halved load steps). Its gain is on the 50 k-tet meshes of model accurate (factorisation 85 % of an iteration; branch: one solve 258 → 129 s with r 0.8, no cap). Default `newton_reuse` 0; `newton_reuse_max` 4 when on (no cap: more iterations and 2e-4 mm here).
- **mps is not reproducible run to run:** the same forward twice on the M2 (main, auto = mps float32 umfpack) took 96 and 88 Newton iterations and ended 1.2e-5 mm apart (the GPU's scatter-add order); cpu float64 is bit-reproducible. Main and Domenico's branch after the merge: cpu float64 identical bit for bit (solution and Jacobian with the nu column).
- mps needed the materials' constants as tensors (`ones_like(J)`): with Python numbers forward mode made a float64 that mps does not have.
- karl23: the float64 reference from rest failed (`fail_maxit` ×10 down to the minimum load step), not a float32 problem: the fit reached that load by warm starts.

### 7k. Volume mesh convergence, no vessels (server, 2026-12-10, `mesh_pilot/<p>_h<maxh>`, `analysis/mesh_pilot.csv` on the server)

Before a campaign v4 on finer meshes (the base of model accurate). Each case rebuilt from scratch (`ct` → `fit`) with `fem_setup.mesh_size_mm` = Netgen maxh 10 / 7 / 5 / 3.5 / 2.5 mm, the v3 model (inflated hilum, barrier onset 0.03), fit of q0 + E (`fitE`), `max_solve_s` 1800. The surface (ACVD, ~480 nodes) is the same at every maxh: only the inside is refined. E fitted [Pa] (difference from 2.5 mm), tets:

| patient (collapse) | 10 mm | 7 mm | 5 mm | 3.5 mm | 2.5 mm |
|---|---|---|---|---|---|
| karl01 (28 %) | 1273 (−11 %), 2.8 k | 1323 (−7.5 %), 6.4 k | 1380 (−3.5 %), 18 k | 1409 (−1.5 %), 67 k | 1430, 167 k |
| karl04 (48 %) | 534 (−12 %), 5.4 k | 547 (−10 %), 20 k | 573 (−5.9 %), 41 k | 604 (−0.8 %), 185 k | 609, 372 k |
| patient_2 (83 %) | 241 (−16 % from 3.5), 6.7 k | 266 (−6.8 %), 30 k | 276 (−3.3 %), 53 k | 286, 267 k | failed, 454 k |
| karl08 (27 %) | 2142 (−9.4 % from 3.5), 5.6 k | 2271, 17 k | 2346, 41 k | 2365, 154 k | – |
| karl17 (20 %) | 643 (−9.6 % from 3.5), 4.2 k | 668, 9.6 k | 697, 29 k | 711, 90 k | – |

- **The fit does not improve with the mesh:** ASSD within 0.15 mm over 10 → 2.5 mm (karl04 8.46 → 8.34, patient_2 9.92 → 10.1, karl17 6.10 → 6.18); q0 and the collapse % unchanged (q0 within 0.02). The shape error (5–10 mm) is the model's, not the discretisation's.
- **E depends on the mesh:** P1 tets are too stiff on a coarse mesh and the fit lowers E. At 10 mm E is 10–16 % below 2.5 mm, more on the larger collapses: the bias is not a constant factor, it also tilts the E rule. The v3 rule is consistent with the 10 mm meshes it is applied on (fast model); a model on a finer mesh (accurate, with vessel E in absolute values) needs a rule fitted at its resolution.
- **3.5 mm is within 1–1.5 % of 2.5 mm** on karl01 / karl04 (karl04 moved 5.4 % from 5 to 3.5 mm, then 0.8 %); patient_2 still moves 3.5 % from 5 to 3.5 mm, its 2.5 mm fit failed: the first solve (from rest, q 0.2 → the start) ran out of `max_solve_s` 1800 s (284 Newton iterations, `fail_maxit` 3, 233 k dofs; time: linear (cuDSS) 943 s = 3.3 s per solve, barrier 475 s = 0.35 s per assembly on the host, torch core 190 s, `_csr` 176 s). At ~450 k tets the barrier and `_csr` (numpy, host) cost as much as the core: the first things to move to the GPU for model accurate.
- **Cost of one fit** (GPU, other jobs running): 10 mm 0.1–0.4 min; 3.5 mm 1.2–4.6, patient_2 32; 2.5 mm 2.5 (karl01), 12 (karl04).
- No failed solve in 22 fits. Chosen for campaign v4: 3.5 mm (user, 2026-12-10).
- **The 10 mm runs are a regression check of the current main on the GPU:** rebuilt from scratch (ct, ACVD, hilum, Netgen, fit) they reproduce the v3 `fitE_on003` fits: E within 3e-11 Pa (patient_2 6e-8 Pa), q0, ASSD and the number of solves equal.

### 7l. The GPU path of the torch core (`solver.device_tangent`, server GPU, 2026-12-10, `mesh_pilot/<p>_h<maxh>`, runs `fitE_gpu2` vs the pilot's `fitE`)

The same fits as 7k (same setups, `fitE` of q0 + E), rerun with the tangent on the GPU (`DeviceTangent`: CSR values assembled there, barrier there, one cuDSS analysis per run, factorisation kept while the values do not change) against the pilot runs (host path: element blocks to the host, numpy barrier and `_csr`, a new cuDSS analysis per solve). `scripts/compare_runs.py --tol 1e-6`.

- **Same results:** E, q0, ASSD, the state and the volumes equal within 1e-6 on all 7 pairs (10 mm: karl01, karl04, karl08, karl17, patient_2; 3.5 mm: karl04, patient_2). Only times and the Newton path differ (karl04 / karl17 at 10 mm ±2 iterations; patient_2 at 10 mm one more `fail_maxit` recovered by the sub-steps, +68 iterations, the same end point): the kept analysis rounds differently.
- **Mean time per solve [s]** (pilot → GPU path):

| patient | 10 mm | 3.5 mm |
|---|---|---|
| karl01 | 1.17 → 0.66 | – |
| karl04 | 1.45 → 0.67 | 18.4 → 3.5 (5.3×) |
| karl08 | 1.08 → 0.53 | – |
| karl17 | 1.62 → 0.83 | – |
| patient_2 | 2.74 → 1.61 | 208 → 27.6 (7.5×) |

- **Where the time goes now** (3.5 mm, whole fit): karl04 linear 53.5 s over 158 solves (0.34 s each), assembly 16.1 s (torch core 14.3, CSR values 0.4, barrier inside the core); patient_2 linear 224 s over 469 solves (0.48 s each), assembly 65.6 s (core 59.4, CSR 1.7). The barrier and `_csr` (7k: as much as the core at 450 k tets) are gone from the budget; the linear solve is ~3/4 of the time, then the core (`torch.func` tangent).
- **First server run** (`fitE_gpu`): every run fell back to one-shot solves at the first refactorisation: nvmath's `reset_operands(a=...)` drops the plan ("Factorization cannot be performed before plan() has been called"). Fixed (commit 54e40e4): the operands are on the GPU and nvmath works on them in place, so new values and right-hand sides are seen without `reset_operands`; the residual check (now the normwise backward error |Ax − b|∞ / (‖A‖∞‖x‖∞ + ‖b‖∞) < 1e-10) would catch a stale factorisation. No fallback in `fitE_gpu2`.

### 7m. Campaign v4: the v3 model on the 3.5 mm volume mesh (server, 2026-12-10, `FEM_v4_{HD,CZ}`, `fitE_v4` / `loo_v4`, `calibration/E_v4.json`)

Everything rebuilt by the pipeline (`ct` → `fem_setup`, `JOBS=4`, 7 min), Netgen maxh 3.5 mm: 66 k (karl01, karl18) to 267 k tets (patient_2; karl02 235 k, patient_10 206 k, karl04 185 k); the pilot patients have the same meshes as in 7k, tet for tet. Same model as v3 `fitE_on003` (inflated hilum, barrier onset 0.03, ν 0.30), GPU path (7l), `main_calibrate.py --fit E --jobs 4`. Fitted E per patient [Pa], v3 → v4 (`analysis/runs_v4.csv`, the `summarize_runs.py` table of `fitE_v4` / `loo_v4`; its 16-run medians, bound patients included: fit ASSD 6.41, leave-one-out 7.75 mm):

| | karl01 | karl02 | karl04 | karl06 | karl08 | karl17 | karl19 | karl20 | karl24 | patient_1 | patient_10 | patient_2 | patient_3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| collapse % | 25.5 | 52.8 | 51.4 | 23.1 | 28.2 | 24.0 | 65.3 | 58.3 | 24.5 | 58.7 | 47.1 | 86.3 | 36.8 |
| v3 (10 mm) | 1273 | 956 | 534 | 1714 | 2142 | 643 | 432 | 507 | 3030 | 646 | 532 | 241 | 1301 |
| v4 (3.5 mm) | 1414 | 1021 | 604 | 1822 | 2366 | 708 | 542 | 570 | 3515 | 715 | 576 | 285 | 1430 |
| ratio | 1.11 | 1.07 | 1.13 | 1.06 | 1.10 | 1.10 | 1.26 | 1.12 | 1.16 | 1.11 | 1.08 | 1.18 | 1.10 |

| | v3 `fitE_on003` (10 mm) | **v4 `fitE_v4` (3.5 mm)** |
|---|---|---|
| rule log₁₀ E = a + b × collapse % | 3.5183, −0.013229 | **3.5451, −0.012721** |
| E at 25 / 50 / 75 % [Pa] | 1540 / 719 / 336 | 1687 / 811 / 390 (+10 / +13 / +16 %) |
| residual sd / slope error rms (log₁₀) | 0.180 / 0.195 | 0.182 / 0.197 |
| q0 rule a, b | −0.9676, 0.011076 | −0.9687, 0.010975 (r 0.945) |
| patients in the rule | 13 (23–86 %) | 13 (23–86 %): the same three at a bound (karl10, karl18 at 16 kPa, karl23 at 160 Pa) |
| ASSD fit median / mean [mm] | 6.36 / 7.15 | 6.33 / 7.19 |
| ASSD leave-one-out median / mean [mm] | 6.58 / 7.38 | 6.63 / 7.39 |
| LOO − fit median / mean / max [mm] | +0.12 / +0.23 / +0.95 (karl02) | +0.11 / +0.20 / +0.82 (karl02) |
| leave-one-out failures | 0 | 0 |
| cost (GPU, 4 jobs) | | fits 1.1–7.0 min (patient_2 7.0, patient_1 6.5, karl23 5.8), 0 failed solves of 165; leave-one-out 0.25–8.6 min, 0 of 37 |

- **What the finer mesh changes is E, not the fit or the prediction:** E +6 to +26 % (median +10 %), more on the larger collapses (karl19 +26 %, patient_2 +18 %), as the pilot said (7k: P1 too stiff at 10 mm). The rule is shifted up and slightly flatter; its scatter, the fit ASSD and the leave-one-out are unchanged within 0.05 mm. The pilot patients reproduce their 3.5 mm pilot E within 0.5 %.
- So the 10 mm model with the v3 rule stays the fast prediction (same accuracy, consistent E for its mesh); `calibration/E_v4.json` is the reference E for models on 3.5 mm meshes (model accurate: parenchyma at 3.5 mm + vessels), where E must be close to the converged value.
- The three patients at a bound (karl10 +2.29, karl18 +2.40, karl23 +6.64 mm in leave-one-out) are the same as in v3: not a mesh effect.

### 7n. Trees calibre in the collapsed lung, from the centrelines (server, 2026-12-12, `scripts/tree_side_radius.py --gen-max 8`, `analysis/tree_side_radius.csv` on the server)

Radius per generation and side from the thalweg topology alone (branch `avg_radius`, length-weighted median; side from the first-generation ancestor; no surfaces), collapsed side / contralateral side of the pneumothorax CT, divided by the normal left / right ratio of the same generation in inflated CTs (`thalweg_wall_2026-12`: 150 Luna16 + IDC, TotalSegmentator; 114–217 cases per generation). Corrected radius ratio, cohort median [patients]:

| gen | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| airways | 0.97 [6] | 0.70 [2] | 0.90 [10] | 0.89 [11] | 0.95 [11] | 0.98 [11] | 0.98 [11] | 1.00 [11] |
| arteries | 0.94 [11] | 0.68 [10] | 0.75 [14] | 0.90 [14] | 0.99 [14] | 0.98 [14] | 1.01 [14] | 1.00 [14] |
| veins | 1.10 [12] | 1.08 [15] | 0.99 [15] | 0.99 [15] | 1.01 [15] | 0.99 [15] | 1.02 [15] | 0.99 [15] |

Per patient (median over generations 1–8, one vote each), cohort median: airways 0.95 (area 0.89), arteries 0.94 (area 0.88), veins 1.00; no visible trend with the collapse % (karl20 and patient_1, 58 %: 0.89–0.94, as karl01 at 25 %). patient_2: one generation only (its trees are almost absent in the collapsed lung).

- **The trees keep their calibre:** measured 0.94–1.00. An isotropic shrinkage with the whole lung (median collapse 47 %, J 0.53) would give J^(1/3) ≈ 0.81, but that is the wrong reference: the trees lie in the central, less compressed part of the lung (see the ratio-1 baseline below).
- Generations 2–3 (arteries 0.68–0.75, airways 0.70 on 2 patients) are where left and right anatomy differ most (normal L/R 0.60–0.85): the correction is least reliable there.
- **Limits:** distal radii are near the voxel size (pulled towards 1); in the collapsed lung the segmentation misses branches (karl04 arteries gen 4: 11 vs 35), which favours the visible, larger ones and shifts the generation numbering; the vessel calibre also depends on the blood pressure and on the perfusion of the collapsed lung, not only on stiffness; the central generations lie near the hilum, where the parenchyma compresses less than on average. The radius says nothing about the axial shortening: see below.
- **Branch length** (median branch length per generation, same correction): cohort median per generation 0.79–1.23 with no trend (airways 0.97 / 1.03 / 0.79 / 1.13 at gen 3–6, arteries 1.23 / 0.94 / 0.92 / 1.03, veins 0.83 / 0.83 / 1.00 / 0.86); per patient (generations 1–8) airways 0.95, arteries 1.01, veins 0.97, but 0.62–1.33 between patients: noisy, since a missed bifurcation merges two branches into a longer one. Isotropic shrinkage would give ~0.81. Lumen volume J ≈ r² l per patient, cohort median: airways 0.94, arteries 0.89, veins 0.98 (patients 0.43–1.98), against J ≈ 0.53 of the whole parenchyma.
- **Reading (first, see the ratio-1 baseline below for the correction):** the trees keep their calibre and their length while the parenchyma around them loses about half of its volume. The length is the arc length of the centreline: a slender branch that bends or buckles keeps it, so the length does not show that the trees resist axial compression, only that they do not shorten; the calibre is the firmer evidence. The model's trees are isotropic stiff tetrahedra (they resist bending and axial compression too): the ratio to choose is the one whose tree J matches ~0.9 (`scripts/tree_compression.py`), keeping in mind that it may overstiffen the lung where the real branches would bend.

- **Against the model** (`scripts/tree_compression.py` on Domenico's branch, the `fitE_vessels_r*` fits, mesh `fem/setup_accurate`; volume-weighted median J of the trees' tetrahedra, range over karl01, karl04, karl08, karl17, karl20, patient_10; parenchyma J 0.33–0.84 at every ratio):

  | ratio | 3× | 10× | 30× | 100× | 300× | 50 / 10 |
  |---|---|---|---|---|---|---|
  | trees J | 0.905–0.977 | 0.957–0.990 | 0.979–0.995 | 0.991–0.998 | 0.996–1.000 | airways 0.984–0.996, vessels 0.962–0.989 |

  **Ratio 1 baseline** (trees with the parenchyma's stiffness, same mesh, `fitE_vessels_r1`): trees J 0.80–0.95 (karl01 0.89, karl04 0.81, karl08 0.91, karl17 0.94, karl20 0.81, patient_10 0.83) against parenchyma 0.37–0.81: where the trees lie, the lung compresses much less than on average, with no stiffness at all.

  - The model's radius ratio is J^(1/3) if the tree's tetrahedra shrink isotropically, √J if they do not shorten (as measured): at ratio 1 0.93–0.98 or 0.89–0.97, at 3× 0.97–0.99 or 0.95–0.99. The measured 0.94–1.00 (arteries 0.94, airways 0.95, veins 1.00) is already reproduced at ratio 1–3. The earlier reading (measured area against the model's J: "between 3× and 10×") compared an area with a volume and is withdrawn.
  - **So the CT calibre does not show that the trees are stiffer than the parenchyma:** their place near the hilum explains it. It does not constrain the ratio beyond excluding nothing between 1 and 10×; the only evidence for stiffer trees is the ASSD of the fits (falling with the ratio up to 30×).
  - What stays: the cross-section is kept (within ~5 %), so the tree surfaces can be rebuilt around the moved centreline.
  - **Decision (user, 2026-12-12):** the trees are treated as non-collapsing tubes (cross-section and length kept) whose effect is their stiffness, calibrated by the fits at 100× (ASSD optimum, NEXT.md), with the parenchyma E bounded at 50 Pa; they are represented by their centrelines as axial 1D elements on the fast mesh (`representation: "embedded"`, METHODOLOGY.md 3.4.2), validated against the conforming model (NEXT.md, experiments X1–X3). (Superseded 2026-12-13: the axial elements did not carry the trees' stiffness, 7o; the trees are now a volume fraction of the tetrahedra.)

### 7o. X0: conforming trees at 100× on the cohort (server, 2026-12-12/13, `FEM_v4_vessels_{HD,CZ}`, `fitE_r100`, `analysis/runs_r100.csv` on the server)

The three trees (airways, arteries, veins of `trees_inflated_fitE_v4`) as tetrahedra of their own at `E_ratio` 100, ν 0.45, mesh `fem/setup_conforming_airways-arteries-veins`; E and q0 fitted from `fitE_v4`'s E and `fitq0_vessels`' q0, E bounds 50–16000 Pa, `level_min_improve` 0.001 (`fitE_v4` had 0.005). Eleven fits ran on the pre-merge code of Domenico's branch, five (karl24, patient_1/2/3/10) on main after the merge (5d7dff5, with `fem_setup.structures.representation: "conforming"`): the same physics (bit-identical for the conforming trees).

| | karl01 | karl02 | karl04 | karl06 | karl08 | karl10 | karl17 | karl18 | karl19 | karl20 | karl23 | karl24 | patient_1 | patient_10 | patient_2 | patient_3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E v4 [Pa] | 1409 | 1019 | 604 | 1825 | 2365 | 16000 | 708 | 16000 | 543 | 570 | 160 | 3513 | 714 | 576 | 286 | 1429 |
| E r100 [Pa] | 673 | 540 | 386 | 1520 | 2290 | 10800 | 423 | 16000 | 103 | 106 | 55 | 1830 | 410 | 291 | 133 | 692 |
| E change | −52 % | −47 % | −36 % | −17 % | −3 % | −32 % | −40 % | 0 | −81 % | −81 % | −66 % | −48 % | −43 % | −49 % | −53 % | −52 % |
| ASSD v4 [mm] | 5.51 | 5.18 | 8.33 | 4.82 | 6.33 | 10.19 | 6.17 | 5.93 | 8.79 | 8.08 | 6.50 | 5.50 | 11.26 | 5.92 | 10.07 | 7.50 |
| ASSD r100 [mm] | 5.15 | 4.95 | 7.46 | 4.59 | 6.09 | 10.70 | 5.60 | 7.04 | 6.84 | 7.13 | 6.99 | 4.98 | 8.72 | 5.41 | 9.84 | 6.94 |
| change [mm] | −0.36 | −0.23 | −0.87 | −0.23 | −0.24 | +0.51 | −0.57 | +1.11 | −1.95 | −0.95 | +0.49 | −0.52 | −2.54 | −0.51 | −0.23 | −0.56 |

- **The trees improve the fit in 13 of 16 patients**, most on the large collapses (patient_1 −2.54, karl19 −1.95, karl20 −0.95 mm). On the 13 patients of the v4 rule (without karl10, karl18, karl23): ASSD median / mean 6.33 / 7.19 → 6.09 / 6.44 mm (per patient median −0.52 mm). Over all 16 the median rises (6.42 → 6.89 mm) only because the three worse patients move to the middle of the ranking; the mean falls 7.25 → 6.78 mm.
- **The three worse ones are the v4 bound patients:** karl18 stays at 16 kPa (+1.11 mm), karl10 leaves the bound (10.8 kPa, +0.51 mm), karl23 goes to 55 Pa, at the new lower bound (+0.49 mm, 3 failed solves). Their misfit is not the stiffness of the lung (results 7m): stiff trees add to it.
- **E falls by 40–55 % in most patients** (the trees carry part of the load): median −48 %; karl19 and karl20 −81 % (to ~100 Pa), karl08 and karl06 little (−3, −17 %). The rule will lie lower than `E_v4`'s; how much its scatter changes is in the leave-one-out (pending).
- Cost: 1–4 min for most, karl19 52 min (26 evaluations, 1 failed solve), karl23 38 min, karl20 14 min; 5 failed solves of 235.

**Rule and leave-one-out** (`configs_r100`, `main_calibrate.py --skip-fit --E-bounds 50 16000 --loo-run loo_r100`, `calibration/E_fitE_r100.json`):

| | v4 `E_v4` (no trees) | conforming 100× `E_fitE_r100` |
|---|---|---|
| rule log₁₀ E = a + b × collapse % | 3.5451, −0.012721 | 3.4304, −0.014628 |
| patients in the rule | 13 (karl10, karl18, karl23 at a bound) | 14 (karl18 at 16 kPa, karl23 at 55 Pa left out; **karl10 in**, 10.8 kPa) |
| residual sd / slope error rms (log₁₀) | 0.182 / 0.197 | **0.505 / 0.525** |
| q0 rule | −0.9687, 0.010975 (r 0.945) | −0.7257, 0.009317 (r 0.907) |
| leave-one-out failures | 0 | 2: karl10 (E_pred 289 Pa against its fitted 10.8 kPa), patient_2 (E_pred 159 Pa) |

Leave-one-out ASSD [mm] on the 12 patients in the bounds that both campaigns predicted (no karl10, karl18, karl23, patient_2):

| | karl01 | karl02 | karl04 | karl06 | karl08 | karl17 | karl19 | karl20 | karl24 | patient_1 | patient_10 | patient_3 | median / mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `loo_v4` | 5.39 | 6.00 | 8.60 | 4.86 | 6.44 | 6.63 | 9.10 | 7.99 | 6.02 | 11.23 | 6.21 | 7.51 | 6.54 / 7.17 |
| `loo_r100` | 5.23 | 5.20 | 7.70 | 4.48 | 6.24 | 6.17 | 8.86 | 9.63 | 5.15 | 8.96 | 5.88 | 6.88 | 6.21 / 6.70 |

- **The prediction with the trees is better in 11 of 12 patients** (median −0.42 mm, patient_1 −2.27, karl04 −0.90, karl24 −0.87, karl02 −0.80); LOO − fit median +0.24, mean +0.54 mm (v4: +0.11 / +0.20). karl18 also improves (8.32 → 7.51), karl23 does not (13.1).
- **The rule is three times more scattered** (sd 0.505 against 0.182), and the leave-one-out gains in spite of it. Two causes: karl10 is now inside the bounds (10.8 kPa at 56 %, the outlier that v4 kept out at 16 kPa) and pulls the line; karl19 and karl20 fall to ~100 Pa, far below the line (E_pred 361, 438 Pa: karl20 is the one patient worse, +1.64 mm). The rule without karl10 is to be computed (pending).
- patient_2 (E_pred 159 Pa) failed; it predicted in v4 (10.07 mm at E ~250 Pa). karl10 failed at E_pred 289 Pa, 37× softer than its fit.

**X1, first run: embedded against conforming at the same parameters** (karl01, 2026-12-13, `configs_emb100`, `main_predict.py --from-fit fitE_r100 --run emb100_vs_conf`: E 673 Pa, q0 0.371, the fast 3.5 mm mesh of `FEM_v4` copied into `FEM_v4_vessels_HD/karl01/fem/setup`):

| karl01 | conforming `fitE_r100` | embedded `emb100_vs_conf` |
|---|---|---|
| collapse (target 25.5 %) | 29.8 % | 38.4 % |
| ASSD | 5.15 mm | 6.70 mm |
| cost | ~1 min per solve | 54 s for the whole run (GPU) |

- Centrelines: airways 564 segments / 1064 mm, arteries 1671 / 3113 mm, veins 944 / 1775 mm (2 mm segments); 29 / 66 / 85 mm dropped outside the lung; radius median 2.46 / 1.76 / 2.02 mm.
- Stretch of the segments (length-weighted median, min–max): airways 0.986 (0.73–1.05), arteries 0.974 (0.77–1.12), veins 0.981 (0.62–1.08): the trees work in axial compression and shorten by 1.5–2.5 % (CT: length kept, 0.95–1.01, 7n).
- **At the same ratio the axial elements stiffen the lung much less than the conforming tubes.** A tree has no loops: with axial springs only it is a pin-jointed network whose branches rotate freely at the joints, and the parenchyma moves around them; the conforming tubes at 100× also resist bending and shear, so each tree acts as a stiff frame. Whether the embedded model calibrated on its own (higher ratio) reaches the conforming fit, or bending is needed, is X2.

**X2: embedded ratio sensitivity, fits of E and q0** (2026-12-13, karl01, karl04, karl08, karl17, karl20, patient_10, `configs_emb<r>`, runs `fitE_emb<r>`, `main_calibrate.py --no-loo --E-bounds 50 16000`, `analysis/runs_emb_sensitivity.csv` on the server). Fit ASSD [mm] and E [Pa]:

| | karl01 | karl04 | karl08 | karl17 | karl20 | patient_10 | median / mean |
|---|---|---|---|---|---|---|---|
| no trees `fitE_v4` | 5.51 | 8.33 | 6.33 | 6.17 | 8.08 | 5.92 | 6.25 / 6.72 |
| embedded 1× | 5.51 | 8.29 | 6.33 | 6.16 | 8.05 | 5.92 | 6.25 / 6.71 |
| embedded 10× | 5.49 | 8.22 | 6.29 | 6.14 | 7.85 | 5.82 | 6.22 / 6.64 |
| embedded 30× | 5.47 | 8.16 | 6.27 | 6.19 | 7.73 | 5.76 | 6.23 / 6.60 |
| embedded 100× | 5.47 | 8.06 | 6.25 | 6.17 | 7.55 | 5.73 | 6.21 / 6.54 |
| embedded 300× | 5.50 | 8.02 | 6.23 | 6.19 | 7.32 | 5.71 | 6.21 / 6.50 |
| embedded 1000× | 5.54 | 7.98 | 6.22 | 6.21 | 7.13 | 5.69 | 6.22 / 6.46 |
| **conforming 100× `fitE_r100`** | **5.15** | **7.46** | **6.09** | **5.60** | **7.13** | **5.41** | **5.85 / 6.14** |
| E embedded 1× → 1000× | 1410 → 1410 | 638 → 601 | 2450 → 2530 | 689 → 644 | 534 → 135 | 561 → 554 | |
| E conforming 100× | 673 | 386 | 2290 | 423 | 106 | 291 | |

- Embedded 1× reproduces `fitE_v4` (same fast mesh, no added stiffness): within 0.04 mm. The code adds nothing when it should not.
- **The axial elements barely act:** from 1× to 1000× the mean ASSD falls only 6.71 → 6.46 mm and E does not move (karl01 1410 Pa at every ratio), against −0.58 mm and E −50 % of the conforming trees at 100×. Only karl20 (58 %) reaches the conforming fit (7.13 mm at 1000×, E 135 Pa as the conforming 106), and karl04 (51 %) moves half way: the large collapses, where the strain reaches the trees. The small collapses (karl01, karl08, karl17, ~25 %) gain nothing, where the conforming tubes gave 0.2–0.6 mm.
- 1000× is no longer well posed: 6 failed solves of 112 (patient_10 68 min, 5 failed), the q0 rule loses its correlation (r 0.46).
- **So the stiffening of the conforming trees is not their axial stiffness.** It comes from what a tube of tetrahedra also has: bending, shear and the stiff cross-section that drags the parenchyma around it as one body. With the real radius (1.8–2.5 mm) the bending of the branches as beams is weak against their axial stiffness (ratio ~(r/ℓ)² over a branch of length ℓ), so beam elements alone are not expected to close the gap. What the conforming model has and the line elements cannot have is the 3D stiff inclusion, and on a P1 mesh its effect also spreads to the tetrahedra that share its nodes: part of it may be a discretisation effect, not anatomy (to check).
- **Decision (user, 2026-12-13):** the centreline elements are removed (the centrelines brought no advantage over the surfaces once the trees must stay three-dimensional); the trees enter the model with the trees as a **volume fraction** of the tetrahedra of the mesh without them (`representation: "fraction"`, METHODOLOGY.md 3.4.2), validated against the conforming model (NEXT.md F1–F3). First check (Mac, karl04 v3 10 mm mesh, the whole collapsed-CT trees as stand-ins, one solve at q 0.3): ratio 1 gives the displacement without trees to the last digit (mean 15.486 mm), ratio 100 15.49 → 9.53 mm; φ in 14 s, then cached.

**F1, first run: fraction against conforming at the same parameters** (karl01, 2026-12-13, `configs_frac100`, `main_predict.py --from-fit fitE_r100 --run frac100_vs_conf`: E 673 Pa, q0 0.371, the 3.5 mm mesh without the trees, 66.8 k tets):

| karl01, E 673 Pa, q0 0.371 | conforming `fitE_r100` | embedded (removed) | **fraction** |
|---|---|---|---|
| collapse (target 25.5 %) | 29.8 % | 38.4 % | **27.9 %** |
| ASSD | 5.15 mm | 6.70 mm | **4.92 mm** |
| tree points moved, mean (airways / arteries / veins) | | 14.8 / 18.5 / 16.5 mm | 4.0 / 6.2 / 5.5 mm |
| run | ~1 min per solve | 54 s | 29 s (φ included) |

- Tree volume in the mesh against the surface's on the grid: airways 20.6 / 21.7 mL, arteries 51.7 / 54.6, veins 32.9 / 37.7 (the rest outside the lung); 2530 / 6418 / 4053 tetrahedra touched, mean φ 0.38–0.40 where touched.
- **The fraction carries the trees' stiffness:** collapse within 1.9 points of the conforming model, slightly stiffer as the Voigt mean predicts, and a better ASSD at the conforming fit's parameters.
- **Distance between the two collapsed surfaces** (same 470 surface points in both runs): mean 2.80 mm, p95 4.73, max 7.09 mm, above the 1–2 mm asked at equal parameters. Tree displacement, mean / p95 [mm]: conforming airways 4.95 / 14.9, arteries 7.63 / 17.7, veins 6.83 / 17.2; fraction 4.04 / 12.4, 6.16 / 15.0, 5.52 / 14.3: about 20 % less. Both say the same: at the same ratio the fraction is stiffer than the conforming tubes (the Voigt mean over the crossed tetrahedra). Whether a lower ratio reproduces the conforming 100×, and whether each calibrated on its own fits as well, is F2.

**F2: fraction ratio sensitivity, fits of E and q0** (2026-12-13, the six, `configs_frac<r>`, runs `fitE_frac<r>`, `main_calibrate.py --no-loo --E-bounds 50 16000`, `analysis/runs_frac_sensitivity.csv` on the server). Fit ASSD [mm] / E [Pa]:

| | karl01 | karl04 | karl08 | karl17 | karl20 | patient_10 | ASSD median / mean | rule sd (log₁₀) |
|---|---|---|---|---|---|---|---|---|
| fraction 1× | 5.51 / 1410 | 8.29 / 638 | 6.33 / 2450 | 6.17 / 692 | 8.05 / 534 | 5.92 / 561 | 6.25 / 6.71 | 0.219 |
| fraction 10× | 5.30 / 1220 | 7.90 / 485 | 6.31 / 2400 | 5.97 / 544 | 7.26 / 267 | 5.63 / 448 | 6.14 / 6.40 | 0.259 |
| fraction 30× | 5.19 / 833 | 7.53 / 458 | 6.31 / 2310 | 5.79 / 474 | 6.88 / 176 | 5.46 / 368 | 6.05 / 6.19 | 0.292 |
| fraction 100× | 5.00 / 561 | 7.49 / 376 | 6.22 / 1870 | 5.56 / 380 | 6.51 / 81 | 5.31 / 262 | 5.89 / 6.02 | 0.341 |
| fraction 300× | 4.78 / 371 | 7.82 / 280 | 5.99 / 1330 | 5.39 / 302 | 6.29 / 67 | 5.39 / 195 | 5.69 / 5.94 | 0.324 |
| conforming 100× `fitE_r100` | 5.15 / 673 | 7.46 / 386 | 6.09 / 2290 | 5.60 / 423 | 7.13 / 106 | 5.41 / 291 | 5.85 / 6.14 | |
| embedded 100× (removed) | 5.47 / 1390 | 8.06 / 616 | 6.25 / 2490 | 6.17 / 661 | 7.55 / 402 | 5.73 / 574 | 6.21 / 6.54 | 0.228 |

- 1× reproduces the lung without trees (`fitE_v4`, embedded 1×) to the last digit: the code adds nothing when it should not.
- **The fraction calibrated on its own fits as well as the conforming trees:** at 30× it matches them (mean 6.19 against 6.14 mm, E within ~10–25 %, the stiffness equivalence of F1), at 100× it is better (6.02 mm; per patient within −0.62 / +0.13 mm of the conforming: karl20 −0.62, karl01 −0.15, karl08 +0.13), with a parenchyma E 5–25 % below the conforming one.
- **The ASSD keeps falling up to 300×** on average (5.94 mm), but karl04 and patient_10 turn after 100× (7.49 → 7.82, 5.31 → 5.39): as in the conforming sensitivity, the optimum is around 100×, beyond it the gain is small and patient-dependent.
- The cost grows with the ratio: the E rule scatters more (sd 0.219 at 1× → 0.34 at 100×; the q0 rule r 0.77 at 100×), karl20 goes down to 67–81 Pa with 1–2 failed solves (18 min at 100×). Most fits take 1–5 min (fast mesh), against 1–50 min of the conforming ones.

**F3: fraction 30 / 100 / 300× on the cohort** (2026-12-13, `configs_frac<r>`, `main_calibrate.py --fit E --fit-run fitE_frac<r> --E-bounds 50 16000 --loo-run loo_frac<r> --jobs 2`, `calibration/E_fitE_frac<r>.json`, `f3_fraction.txt` on the server). 48 fits, all exit 0.

| | v4 (no trees) | conforming 100× | fraction 30× | fraction 100× | fraction 300× |
|---|---|---|---|---|---|
| rule log₁₀ E = a + b × collapse % | 3.5451, −0.012721 | 3.4304, −0.014628 | 3.4181, −0.013766 | 3.3651, −0.014676 | 3.2578, −0.01478 |
| left out of the rule (E at a bound) | karl10, karl18, karl23 | karl18, karl23 | karl18 | karl18, karl23 | karl23 |
| residual sd / slope error rms (log₁₀) | 0.182 / 0.197 | 0.505 / 0.525 | 0.514 / 0.531 | 0.490 / 0.510 | 0.460 / 0.481 |
| q0 rule (a, b, r) | −0.9687, 0.010975, 0.945 | −0.7257, 0.009317, 0.907 | −0.7577, 0.008843, 0.877 | −0.6874, 0.008545, 0.875 | −0.6523, 0.009416, 0.844 |
| leave-one-out failures | 0 | karl10, patient_2 | patient_2 (E_pred 141 Pa) | patient_2 (125 Pa) | patient_2 (83 Pa) |

Leave-one-out ASSD [mm] on the same 12 patients as above (no karl10, karl18, karl23, patient_2):

| | karl01 | karl02 | karl04 | karl06 | karl08 | karl17 | karl19 | karl20 | karl24 | patient_1 | patient_10 | patient_3 | median / mean | fit median / mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `loo_v4` | 5.39 | 6.00 | 8.60 | 4.86 | 6.44 | 6.63 | 9.10 | 7.99 | 6.02 | 11.23 | 6.21 | 7.51 | 6.54 / 7.17 | 6.25 / 6.95 |
| `loo_r100` | 5.23 | 5.20 | 7.70 | 4.48 | 6.24 | 6.17 | 8.86 | 9.63 | 5.15 | 8.96 | 5.88 | 6.88 | 6.21 / 6.70 | 5.84 / 6.16 |
| `loo_r100b` (conforming, rule without karl10) | 5.15 | 5.84 | 7.84 | 4.50 | 6.32 | 6.08 | 7.75 | 8.55 | 5.24 | 9.24 | 5.55 | 6.99 | 6.20 / 6.59 | 5.84 / 6.16 |
| `loo_frac100b` (fraction 100×, rule without karl10) | 5.02 | 6.04 | 7.97 | 4.44 | 6.48 | 5.94 | 7.79 | 7.73 | 5.27 | 8.99 | 5.48 | 7.08 | 6.26 / **6.52** | 5.89 / 6.08 |
| `loo_frac30` | 5.08 | 5.46 | 7.81 | 4.61 | 6.45 | 6.12 | 9.01 | 7.72 | 5.58 | 9.17 | 5.74 | 7.15 | 6.29 / 6.66 | 6.05 / 6.26 |
| `loo_frac100` | 5.11 | 5.34 | 7.80 | 4.41 | 6.42 | 6.06 | 8.75 | 8.88 | 5.18 | 8.70 | 5.74 | 6.91 | 6.24 / **6.61** | 5.89 / 6.08 |
| `loo_frac300` | 5.08 | 5.40 | 8.31 | 4.31 | 6.27 | 5.82 | 8.60 | 9.78 | 4.76 | 8.50 | 5.99 | 6.70 | 6.13 / 6.63 | 5.69 / 5.99 |

- **The fraction predicts as well as the conforming trees at every ratio:** mean leave-one-out 6.66 / 6.61 / 6.63 mm against 6.70 (differences per patient, median +0.14 / −0.09 / −0.16 mm; better than the conforming in 4 / 7 / 7 of 12). All three are better than no trees in 11 of 12 patients (median −0.40 / −0.52 / −0.53 mm); karl20 is the one worse in all, as for the conforming (+1.64 conforming, −0.27 / +0.89 / +1.79 fraction).
- **Between the ratios the leave-one-out hardly changes** (mean within 0.05 mm): the higher ratio fits better (fit mean 6.26 → 5.99) but the gap fit → prediction grows (+0.40 / +0.53 / +0.63 mm), and at 300× karl04 (8.31) and karl20 (9.78) get worse, as in F2. 100× has the lowest mean and is the ratio of the conforming campaign.
- **The rule stays about as scattered as the conforming one** (sd 0.46–0.51 against 0.505; v4 0.182): with stiff trees the fitted E of the large collapses spreads (karl19, karl20 at 0.2–0.4 of the rule's slope, karl10 at 24–34×). karl10 is inside the bounds in all three and predicts (13.6–13.8 mm, it failed in `loo_r100`); karl23 predicts badly in all (13.5–14.2 mm).
- **karl10 is what scatters the conforming rule:** without it (`loo_r100b`, `calibration/E_fitE_r100_nokarl10.json`: 3.4757, −0.018087, q0 rule −0.7287, 0.009544, r 0.918) the sd falls 0.505 → 0.273 (slope error ×3.4 → ×2.0) and the leave-one-out mean 6.70 → 6.59 mm (karl19 −1.11, karl20 −1.08, karl02 +0.64). The fraction rules keep karl10 (inside the bounds in all three): the same exclusion is to be run on them before comparing the rules; their leave-one-out is already at the level of `loo_r100b` (6.61 against 6.59 mm, per patient median +0.04).
- **patient_2 fails in every model with the trees** (E_pred 159 / 56 / 141 / 125 / 83 Pa: conforming, conforming without karl10, fraction 30 / 100 / 300×), and predicted in v4 at ~250 Pa. Its leave-one-out extrapolates (86 % collapse, the other patients ≤ 65 %), but that is not the whole story: at 100× E_pred 125 Pa is about its own fitted E (gravity slope 3.60 against the fit's 3.56), so the model has an equilibrium there that the fit reached and the forward run does not. `predict.log`: the first four solves from rest fail (q0 0.72 → 0.09, mostly `fail_maxit`, ~7 min each on the GPU) and `forward.FAILS_FROM_REST` stops the search. The fit got there by continuation (from a stiffer start, then lower E with a warm start); the forward run has none: a robustness problem of the forward at a large gravity slope, not of the physics. Its mesh: 266 k tetrahedra, trees 3.6 / 2.4 / 7.6 mL in the mesh.
- **Decision (user, 2026-12-13):** the fraction at 100× is the model with the trees; karl10 out of its rule; the forward volume search continues in E when the solves from rest fail (`forward.find_q0_by_continuation`, METHODOLOGY.md 5). **`loo_frac100b`** (2026-12-13, `calibration/E_fitE_frac100_nokarl10.json`: 3.4073, −0.0179, residual sd 0.291, slope error rms 0.325 (×2.11); q0 rule −0.6897, 0.008721, r 0.882; 13 patients): leave-one-out mean 6.52 mm on the 12, the lowest of all (conforming without karl10 6.59, better in 6 of 12; no trees 7.17, better in 10 of 12); without karl10 the sd falls 0.490 → 0.291, as for the conforming (0.273). patient_2 fails again, now at E_pred 47 Pa (slope 9.6, 2.7× its fit's 3.56): the rule without karl10 is steeper and extrapolates further to 86 % collapse.
- Cost: the fraction runs on the mesh without the trees (no remeshing); the three campaigns of 16 fits + 16 predictions ran one after the other in one session at `--jobs 2`.


### 7p. Apple Accelerate sparse LU as the linear solver on a Mac (Mac M2, macOS 26.5, 2026-12-13)

Why: the Accurate (fraction) model in 3D Slicer on a Mac (CPU, SuperLU in symmetric mode) did not finish its first solve on karl04 in 8 min (190 k tetrahedra at 3.5 mm). The cost is the sparse factorisation. Accelerate (macOS's own, multithreaded) has a sparse LU since macOS 15.5, without a Python binding: `fem/solvers/accelerate.c` (ordering + symbolic analysis once per pattern, numeric LU, solve with many right-hand sides), built into `libaccsparse.dylib` (universal arm64 + x86_64, shipped with the package), called by ctypes from `fem/solvers/accelerate.py`; `linear_solver: "accelerate"`, first of the host order in `device.py`.

Tangents of converged fits (one assembly at the run's state, float64, free dofs; nearly symmetric: |A − Aᵀ| / |A| 9e-4, the follower pressure), random right-hand side; time of one factorisation (Accelerate: numeric, after a symbolic analysis made once per run) and relative residual:

| mesh | dofs | nnz | SuperLU symmetric (`superlu_sym`) | Accelerate LU, METIS | symbolic (once) |
|---|---|---|---|---|---|
| karl04 FEM_v3, 10 mm (fast) | 3 438 | 0.13 M | 0.1 s | 0.01 s | 0.02 s |
| karl01 FEM_v4, 3.5 mm | 34 974 | 1.5 M | 9.6 s | 0.22 s | 0.47 s |
| karl04 FEM_v4, 3.5 mm (= Accurate in Slicer) | 95 754 | 4.2 M | 137 s | 1.85 s | 1.9 s |

- Residuals 1e-14 for all (SuperLU the same). Orderings on karl04 3.5 mm: METIS 1.85 s, MT-METIS (Accelerate's default for LU on macOS 26) 4.4 s, AMD 7.1 s; LU with full threshold pivoting 3.7 s. UMFPACK (scikit-umfpack, 32-bit indices) runs out of memory on that matrix. A solve with 30 right-hand sides (the fit Jacobian) 0.21 s.
- **Whole solves** (torch core on the CPU, float64, a run's load from rest): karl04 10 mm (fast) 11.3 s → 6.2 s (linear 5.1 → 0.8 s, 105 / 99 Newton iterations), the surface equal to 1e-13 mm; karl01 3.5 mm 42 s with Accelerate (linear 14 s for 57 factorisations, assembly 27 s; SuperLU would spend ~9 min in 57 factorisations), equal to the server's fit to 2e-6 mm. With Accelerate the assembly is what remains (torch on the CPU, ~1.9 s per tangent on karl04 3.5 mm).
- **Precision with Metal float32 + Accelerate** (the Mac default: mps, float32, newton_tol raised to 1e-6): the linear solve stays float64 on the host, so Accelerate changes nothing (vs SuperLU 1.6e-13 mm); the difference is the float32 assembly. karl04 10 mm: max 1.1e-5 mm from cpu float64 (cpu float32 9.5e-6: the float32, not the device), time 6.7 s vs 6.2 s. karl01 3.5 mm: max 1.4e-4 mm, solve 29 s vs 43 s (assembly 14.5 vs 28 s, linear 14 s both, 53 / 57 iterations). Against the ASSD of the fits (5–9 mm) and the CT voxel (~1 mm) negligible; on the large meshes Metal now pays (×2 on the assembly), on the 10 mm one it does not.
- **In 3D Slicer 5.13 ARM** (karl04, `--collapse target`, 6 frames, Metal float32 + Accelerate, 2026-12-13): fast 1.4 min (with the geometry), ASSD 9.01 mm; accurate (fraction, 190 k tets, 98 k dofs) 16.9 min: fem_setup 41 s, collapse step 965 s (trees + sign check ~1.5 min, first solve from rest 6.6 min with one `fail_maxit`, the other 3 solves 1.5 min, the sequence 6.4 min); 191 factorisations at 2.0 s, 751 assemblies at 0.21 s; collapse 51.30 % for 51.34, E 308 Pa, ASSD 7.37 mm. With SuperLU the same run would take ~7 h of factorisations.
- **Modified Newton** (`newton_reuse` 0.8, max 4, same run from the terminal): collapse step 965 → 749 s (first solve ~5 min, search 1.7 min, sequence 383 → 225 s), factorisations 191 → 166 (95 iterations reused, 258 iterations instead of 191), linear 380 → 318 s; the surface within 1.1e-5 mm, ASSD 7.371 mm the same. Made the platform's rule (`device.resolve_reuse`: 0.8 with accelerate on ≥ 30 000 free dofs; user 2026-12-13).
- The dylib loads in 3D Slicer 5.13 (ARM) and 5.12 (x86_64 under Rosetta). On macOS < 15.5 or another system the module raises ImportError and the standard takes the next solver.

## 8. Evidence behind the design choices

- **No alignment, `plane` loss** (2026-10-05, registered setup): with `hilum_rigid` alignment karl04 was 14.6 mm from the real collapsed surface, against 3.1–3.3 mm unaligned with the plane loss; the alignment rotated the target ~16° and put up to 22 target points beyond the wall (20.6 mm).
- **No registration** (2026-10-27, 15 patients, still-point clamp): median ASSD 2.20 (registered) vs 2.24 mm; less rotation (−2.9° median), 1–4 min faster. The registered reference volume was wrong on karl23 (1984 vs 2554 mL, Dice 0.85: collapse 37 instead of 51 %) and karl20 (−7 %); patient_2 9.3 vs 3.6 mm.
- **Hilum-only clamp** (2026-10-28): without registration the still-point clamp covered 19–58 % of the surface. Hilum only: clamped surface 43 → 5 % (median), pressure rule r 0.70 → 0.97, at the cost of ASSD 2.20 → 2.89 mm and rotation 4.5 → 10.3°.
- **Symmetric loss** (2026-10-28): with the one-sided loss karl23 / patient_1 / patient_2 shrank onto part of the target (collapse 93–98 % vs real 51–86 %, ASSD 24–27 mm). Symmetric: ASSD 4.0 / 2.9 / 5.0 mm, collapse 51 / 57 / 84 % (real 51 / 59 / 86 %); the other 12 within ±0.4 mm; pressure rule r 0.87 → 0.98.

## 9. Other open points

- Rotation of the large collapses (section 2), to check in the sequences.
- Regions at the p/E bounds; K = 40 pressures poorly identifiable.
- Neo-Hookean does not limit the local volume ratio near that of airless tissue (~0.1–0.2).
- Patient position in the collapsed CT (should be supine): it sets the direction of the gradient.
