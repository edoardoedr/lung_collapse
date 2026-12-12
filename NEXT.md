# Next steps

Open tasks only. Methods in [METHODOLOGY.md](METHODOLOGY.md), results and the evidence behind past decisions in [analysis/results.md](analysis/results.md), code in [CLAUDE.md](CLAUDE.md). What was done is in the git history (`git log -- NEXT.md`; the long version before the 2026-11-19 cleanup: `git show 8cc1308:NEXT.md`).

**Goal.** A FEM model of the lung collapse in VATS, calibrated on the patients (inflated cavity + collapsed lung from one CT), used (1) to predict the collapse of a new lung from its inflated CT (3D Slicer extension) and (2) to generate the training data of a GNN surrogate.

## Live surgery simulation (from Domenico's branch `exp/live-surgery-simulation`, 2026-12-02)

Goal: from the supine CT of a new patient, the collapse in the operating position, to help the surgeon find the tumour early in the collapse. Supine must not change.
- [x] Collapse position: `physics.gravity.turn` "inflated" (default: turned with the lung inflated, then collapsed) / "collapsing" (before); METHODOLOGY.md 3.3, results 5l.
- [ ] Airways and vessels in the mechanics (stiffness per element inside their surfaces): Domenico's model accurate (conforming mesh, on his branch, version 0.5.0), the user tries it first (2026-12-11). Below are the pull-back of the trees, the first fits and the alternatives to the conforming mesh.
- [x] **Pull-back of the trees** (`scripts/trees_to_inflated.py` on main, 2026-12-11; from Domenico's script on his branch).
  - **Inputs:** the cut trees `centerlines_{HD,CZ}_thalweg_wall_haversack_2026-12/<p>/final_export_{airways,artery,veins}/{clipped_surface,cut_centerline}.vtk`.
  - **Output:** `trees_inflated_fitE_v4/<p>/<tree>_inflated.vtk`, through the `fitE_v4` fits.
  - **Fixes against his version:**
    - the file names without the prefix;
    - a second, wider tetrahedron search: 6–19 of 40 000 points deep in the lung, up to 44 mm, were dropped with their triangles;
    - the defaults are now v4.
  - **Cross-section kept (`--vessels rigid`, default):**
    - the centreline is pulled back through the fit;
    - each surface point keeps its offset from the centreline, turned by the local rotation of the inverse deformation (polar decomposition, averaged over 2 mm of centreline, the nearby centreline points blended).
  - **Why:** mapped as parenchyma (`--vessels follow`, the method before), the vessels inflate with the lung. On patient_2: radius ×1.10–1.32 (median), ×1.6–1.9 (p95), so 1.2–1.7× more stiff section in the model accurate.
  - **Still to check in Slicer:**
    - a few stretched triangles at bifurcations or cut ends (patient_2: edge ratio p99 1.9–3.7, max 10 in the airways);
    - patient_2 keeps only 2.6–5.7 % of the cut trees' points: not the cut nor the frame. Inside its collapsed lung the full trees (before the cut) have only 37 / 73 / 48 mm of centreline (airways / arteries / veins), against 1000–8000 mm in the other patients: the atelectatic lung has no segmented trees (2026-12-11).
    - Cut (`max_generations` 6 for every patient and tree, 2026-12-11): it keeps 33–88 % of the centreline length inside the collapsed lung (median ~55 %), with radius 1.5–2.8 mm at generation 6. Outlier: karl06 airways keep 10 % (351 of 3425 mm): their tree enters the lung about two generations later than the others (first long branch g4–5 instead of g2–3); `max_generations` 8 would keep ~50 %. Generations counted from the root are not aligned across patients: count them from the lung entry, or cut by radius.
  - **Known limits:**
    - the fit misses the real collapsed lung by ~6 mm (ASSD): tree parts outside the fitted lung are extrapolated (≤ `--margin` 6 mm) or dropped;
    - the rigid section assumes that the vessels are not compressed in the collapse (reasonable for airways and arteries, less for small veins).
- [ ] **First fits of the model accurate** (user, 2026-12-11), on Domenico's branch with the pulled-back trees, in a new output folder built from scratch: `FEM_v4_vessels_{HD,CZ}/<p>` (all the steps `ct` → `fit`, run `fitq0_vessels`; the v4 folders untouched).
  - **E fixed per patient** at its `fitE_v4` value, q0 fitted. Reason: his `config.py` refuses E fitted with structures of their own material, because their E is absolute and their ratio to the parenchyma would change with E.
  - **Structures' E** = ratio × the patient's E: airways 50×, vessels 10× (his placeholders).
  - **Compare with `fitE_v4`:** q0 / p0, ASSD, collapse %, solve times.
  - **patient_2** (2026-12-11): its first solve from rest failed with and without the vessels, and also with main's code. The fit at a fixed E had never had to solve the full load from rest: `fitE_v4` arrived there from E 1360, and `loo_v4` used the volume search with halving. Fixed on main by `fit.start_by_volume`: after a failed first solve, the start comes from the volume search, as the forward run does (test `test_fit_start_by_volume`). On Domenico's branch since 98e4395. Refitted with the vessels (`solver.newton_reuse=0`): start q0 1.05 by volume in 5 solves, then the fit reached the target volume (13.7 %), ASSD 9.95 mm (`fitE_v4` 10.07, no deformation 42.09), 9 solves (1 failed), 10.5 min.
  - **Results** (2026-12-11, all 16, `solver.newton_reuse=0`; on the server `lung_collapse_dr/analysis/runs_v4_vessels_{HD,CZ}.csv`): against `fitE_v4` (which fitted E and q0, here q0 only at its E), ASSD median −0.15 mm (better in 11 of 16; patient_1 −2.4, karl04 −0.7; worse karl19 +1.3, karl20 +1.2, karl18 +0.9, karl10 +0.4, karl23 +0.25), q0 median +28 % (2.5 % patient_2, whose trees are almost empty, to 74 % karl23): the trees stiffen the lung by about a quarter at a fixed E, so a free E would come out lower. karl10, karl18 (E 16000 Pa) and karl23 (160 Pa) are at the E bounds of `fitE_v4`: their trees at 50× / 10× are meaningless (800 kPa airways). Times 0.2–2.5 min except karl23 and patient_2 (~11 min, a failed first solve). To check: karl24 ends at q0 0.300 exactly, the start value.
  - **E fitted with the trees as ratios** (2026-12-12, run `fitE_vessels`, `physics.materials.<s>.E_ratio` 50 / 10 on Domenico's branch 10ec423, start at the `fitE_v4` E and the `fitq0_vessels` q0, `fit.level_min_improve` 0.001: at 0.005 karl01 stopped while E was still falling): E median −20 % against `fitE_v4` (in bounds; karl19 543 → 172 Pa, karl20 570 → 184, both near the lower bound; karl19 52 min, 126 Newton maxit failures), ASSD better in 13 of 16 (median −0.19, mean −0.35 mm; patient_1 −2.4, karl19 −1.5); karl10, karl18, karl23 still at the E bounds and worse (+0.2 to +0.9). karl08 did not move from its start (E and q0 identical to 10 digits): to check from another start. Next: the rule and the leave-one-out (`main_calibrate.py --skip-fit` on configs with the trees) against `loo_v4`.
  - **Rule and leave-one-out with the trees** (2026-12-12, `calibration/E_fitE_vessels.json`, run `loo_vessels`, configs from `make_vessel_configs.py`): 12 fits in the rule (karl19 now at the lower bound too, E 172 < 176 Pa), log₁₀ E = 3.5432 − 0.015318 × collapse % (E at 25 / 50 / 75 %: 1446 / 598 / 248 Pa, v4 1687 / 811 / 390), residual sd 0.262 (v4 0.182), slope error rms 0.289 (v4 0.197): the rule is worse, mostly karl20 (fit E 184 Pa near the bound, predicted 515). Leave-one-out against `loo_v4`, same patient: better in 12 of 15 (median −0.20, mean −0.28 mm; patient_1 11.23 → 9.18, karl04 / karl23 −0.69, karl24 −0.48, karl02 −0.44), worse karl20 (+1.11, 7.99 → 9.10), karl10 (+0.49), karl18 (+0.03). LOO − fit median +0.27 / mean +0.36 mm (v4 +0.11 / +0.20): the gain comes from the fit with the trees, partly lost to a less precise E rule. patient_2's prediction failed (E_pred 118 Pa, below the fits' bound: log to read); it is left out of the vessel statistics anyway.
  - **Sensitivity to the ratio** (2026-12-12, uniform ratio for the three trees, `fitE_vessels_r{3,10,30}`, E and q0 free from the `fitE_v4` E; E Pa / ASSD mm):

    | | v4 (no trees) | 3× | 10× | 30× | 50 / 10 |
    |---|---|---|---|---|---|
    | karl01 | 1409 / 5.51 | 1374 / 5.44 | 1305 / 5.34 | 963 / 5.28 | 1159 / 5.34 |
    | karl04 | 604 / 8.33 | 498 / 8.04 | 450 / 7.86 | 441 / 7.59 | 469 / 7.66 |
    | karl08 | 2365 / 6.33 | 2433 / 6.31 | 2371 / 6.28 | 2365 / 6.20 | 2365 / 6.20 |
    | karl17 | 708 / 6.17 | 629 / 6.11 | 568 / 5.98 | 506 / 5.81 | 538 / 5.96 |
    | karl20 | 570 / 8.08 | 288 / 7.77 | 205 / 7.57 | 160 (bound) / 7.36 | 184 / 7.53 |
    | patient_10 | 576 / 5.92 | 521 / 5.76 | 442 / 5.64 | 377 / 5.53 | 414 / 5.63 |

    - The ASSD falls with the ratio in all six, with no optimum up to 30× (3× → 30×: −0.11 to −0.45 mm): the data want stiffer trees. E falls with the ratio (the trees carry part of the stiffness); karl08's E barely moves from its start at any ratio.
    - karl20's E already halves at 3× (570 → 288 Pa): its near-bound E is not only too stiff trees.
    - Stiffer vessels count more than stiffer airways: 50 / 10 against 10× uniform (only the airways differ) gains 0–0.04 mm except karl04 (0.20); 30× uniform beats 50 / 10 by 0.06–0.17 mm.
  - **Calibre of the trees on the CT** (2026-12-12, analysis/results.md 7n): collapsed / contralateral radius corrected by the normal left / right ratio, generations 1–8: airways 0.95, arteries 0.94, veins 1.00 (isotropic shrinkage with the lung would give ~0.81): the trees keep their calibre. Next: the branch length ratio (axial shortening, same script) and the model's J in the trees' tetrahedra per ratio (`scripts/tree_compression.py` on Domenico's branch) against it.
  - **Next:** 100× / 300× on the same six, to find where the ASSD levels off; then the chosen ratio on the 16 with the rule and the leave-one-out (the criterion: the leave-one-out, not the fit ASSD). With stiffer trees more patients reach the E lower bound (160 Pa): whether to lower it is the user's decision.
- [ ] **Model fast / accurate: explicit keys instead of an implicit switch** (user, 2026-12-11; to agree with Domenico before his branch is merged into main, when it becomes the package's interface, Slicer included). On his branch "accurate" is inferred from a structure having a material of its own, and that one fact changes three independent things:
  - **physics:** the structures' materials (`physics.materials`): fine;
  - **mesh:** the refinement at the structures, in `fem/setup_accurate/`;
  - **numerics:** `newton_reuse` 0.8 with no cap (`config.ACCURATE_NEWTON_REUSE`), set without the user asking.
  - **Problems:**
    - hidden choices: the modified Newton made patient_2's first solve fail on the server GPU (2026-12-11: fail_maxit 12, 217 reused iterations, 460 s), where with cuDSS it barely pays; the fits run with `--set solver.newton_reuse=0`;
    - comparisons not clean: the vessels change the mesh and the solver too (his karl01 mesh: parenchyma 5.1 mm instead of 3.5, E ~3.5–7 % lower);
    - no room for other representations, e.g. stiff vessels on the fast mesh (embedded 1D, below).
  - **Proposal:**
    - explicit, independent keys:
      - `physics.materials.<structure>` (as now);
      - `fem_setup.structures.<structure>.representation`: `passive` | `conforming` (his refined mesh) | later `embedded`;
      - the solver numerics: from the platform rules (`fem/solvers/device.py`) and what the config writes, never from the model;
    - "fast" and "accurate" as presets (default files like `predict_default.json`) that fill those keys; `--model fast|accurate` stays for Slicer, and `config_used_*.json` shows everything;
    - each preset with its own calibration (rule file): the vessels change E, so the accurate model needs its E rule. This needs the structures' E as a ratio to the parenchyma's, so that E can be fitted with them;
    - the setup folder named from its content (structures + representation + refinement) instead of one `setup_accurate/`, so that variants do not overwrite each other.
  - Not before the first fits with the vessels (`FEM_v4_vessels`): those run with his branch as it is.
- [ ] **Alternatives to the conforming mesh** (to discuss with Domenico; his conforming model is the reference for validating them).
  - **(a) Embedded 1D elements on the centrelines** (preferred):
    - how: each centreline point tied to its host tetrahedron by barycentric coordinates (no new unknowns, as the pull-back); each segment adds an axial energy E·A/L, later bending E·I from consecutive segments; A and I from the centreline `Radius`, the tube wall for airways and vessels (E_eff ≈ E_wall·2t/r);
    - pros: the mesh of the fast model (no Netgen refinement, same graph for the GNN, a term added to `torch_physics.py`); a few thousand segments; the ratio is a clean parameter;
    - to do: extend the CSR sparsity (a segment couples up to 8 nodes);
    - known effects: the volume counted twice (negligible at high ratio); stresses concentrated at the element scale;
    - reference: the embedded element method, e.g. Garimella & Kraft 2017 for axonal fibres in the brain;
    - validation: same trees and ratio on karl01 against the conforming model; target ≤ 1–2 mm on the collapsed surface and the tree displacement.
  - **(b) Homogenised material per tetrahedron:** the volume fraction of vessel from the raster, anisotropic along the centreline direction (fibre term). Cheap, but smeared at 3.5 mm: for the small branches below the centreline resolution.
  - **(c) Separate vessel meshes tied by mortar / penalty:** only if the sliding of the bronchovascular bundle turns out to matter.
- [x] Tumour (0.4.0): its segment as a closed surface (`inputs.tumour`), passive (material = the parenchyma's), tracked through the run and the sequence; `physics.materials` ready for other materials (METHODOLOGY.md 5.1).
- [ ] Materials of their own for the tumour / vessels: their elements in the mesh (Netgen subdomains, or a local refinement: results 5m) and a material per element in the cores.
- [ ] Slicer extension: merge its branch `exp/live-surgery-simulation` (tumour input) with `physics.materials` (it writes `physics.material.nu`) and pin 0.4.0.

## Server runs

**Current reference: campaign v3** (2026-12-02/03, analysis/results.md 7g–7h): `FEM_v3_{HD,CZ}/<p>`, Netgen setups by the pipeline, hilum on the inflated lung, compression barrier onset 0.03; runs `fitE_on003` / `loo_on003`, rule `calibration/E_v3_on003.json` = the built-in rule of the package 0.3.0 (tag `v0.3.0`); 0.3.1 (tag `v0.3.1`, extension pinned to it) adds only the collapse position turned inflated (`physics.gravity.turn`), same rule. `FEM_v2` stays as the reference of the old calibration.

- [x] **Before v4: the GPU path of the torch core** (2026-12-10, `DeviceTangent`, option `solver.device_tangent`): validated on the server (results 7l): the pilot fits reproduced within 1e-6, 3.5 mm 5–7.5× faster per solve. Still to try: patient_2 at 2.5 mm (failed in the pilot on `max_solve_s`).
- [x] **Campaign v4: the v3 model on a finer volume mesh** (no vessels; the base of model accurate): 3.5 mm (user, 2026-12-10, results 7k); run 2026-12-10 (results 7m): E +10 % (median, +6 to +26 %, more on the larger collapses), fit and leave-one-out unchanged; rule `calibration/E_v4.json`. The fast prediction stays on 10 mm with the v3 rule. Model accurate: parenchyma at the same `mesh_size_mm` as v4 (3.5) + the local refinement at the vessels, so that the change of E is the vessels' and not the mesh's (Domenico's karl01 mesh: parenchyma median 5.1 mm = E ~3.5–7 % low); check whether the 480-node surface limits the grading at the hilum (vessel elements 4.3 mm for 2.2 asked, results 5n). Rule 3.5451, −0.012721 (E at 50 % 811 Pa, v3 719). Table `analysis/runs_v4.csv`.
- [ ] **karl17 hilum on the inflated lung** (airways ring 76 mm, veins 57 mm from the hilum; also karl20, veins ring): look at `FEM_v3_HD/karl17/hilum/rings.vtp` + `hilum_anchor.mrk.json` in Slicer; fix the ring choice or accept it as a case where the extension must warn. It is the main source of the rule scatter.
- [ ] **Copy the server runs to the Mac** (`results/FEM_v3/<p>/`: runs `fitE*`, `loo*`, `c3_*`, setups without `problem.npz`, hilum, ct, logs), so that they can be analysed here.
- [ ] V3 tables: `python scripts/summarize_runs.py /home/jovyan/Dataset_Lungs/{HD_dataset/FEM_v3_HD,CZ_dataset/FEM_v3_CZ} --runs fitE_on003 loo_on003 fitE_nobar loo_nobar --out analysis/runs_v3.csv` (download it to the Mac).
- [ ] Compression barrier (METHODOLOGY.md 3.4.1, analysis/results.md 5j–5k):
  - C2: the model's collapsed density ρ̄₀ / J by antero-posterior thirds against the CT (results 5e: posterior / anterior 1.1–2.4).
  - [x] C3 (2026-12-03, results 7i): at 12 mmHg the lung goes to the compression limit, the final volume is set by φ (CT density, emphysema), the collapse % hardly by E (≤ 5 points over E 0.7–2 kPa), the shape by 2–8 mm. All 24 converge (turned inflated).
  - [x] Decided (user, 2026-12-03): **E fixed at 1.2 kPa in the pressure-driven mode** (collapse % reliable, a few mm on the shape; the rule is calibrated on pneumothoraces, not on insufflation).
  - [x] Implemented (2026-12-03): `predict.PRESSURE_E_PA`; the extension sets E 1200 Pa when driven by the pressure (it passes `--E`, so it works with 0.3.1).
  - C4: karl08, karl17 with `physics.emphysema=false`: how much the trapped air changes the final volume.

## Data

- [ ] **Re-segment** (results 5h, labelmaps `results/<p>/qa_segmentation.nrrd`; `04_Data/Patients_status.xlsx`, column "Segmentation check"): karl10 collapsed lung (heart / mediastinum inside); karl17, karl24 (and karl18) cavity base (diaphragm / abdomen inside); karl23 contralateral (right) lobes (dark clusters outside the lung). Then on the server `check_inputs geometry hilum fem_setup`, `fit_final`, `pred`; locally `scripts/ct_density.py --config ... --write-config`; recalibrate the E rule if a patient enters the E bounds.
- [ ] Decide (user): the pleural effusion of patient_1 and patient_2: leave it in the cavity, or remove it from the wall.
- [ ] **patient_6, the only real inflated / collapsed pair:** segment the left pleural cavity of `patient_6_3`; rigid registration 6_1 → 6_3 (right lung / airways). It measures the error of using the cavity as the reference (true collapse %, cavity vs true lung volume and shape) and gives one more patient.
- [ ] karl21: segment the left cavity and the collapsed lung (the CT exists).
- [ ] Emphysema: the phase of the CTs (inspiration or not: LAA% depends on it).

## Model

- [ ] Check the rotation in the collapse sequences where the collapse is large (karl23 73°, patient_2 44°, patient_1 34°, karl04 32°; median 11°).

## 3D Slicer extension and package

- [ ] The inflated-lung CT mode (`ct` step without the collapsed lung) has never seen a real preoperative CT: check it when one is available.
- [ ] Open: hilum clamp from the airways only, or the vessels required too (the extension needs them segmented).
- [ ] **Slicer: device choice in the extension's UI** (user, 2026-12-10). A selector "Device: Automatic | CUDA GPU | Apple GPU (Metal) | CPU", default Automatic = the package standard (`solver.device: null`: cuda > mps > cpu; the extension passes nothing). The other entries set `solver.device` (`cuda`, `mps`, `cpu`); only the devices available on that machine are enabled (`eurelaps_lung.fem.solvers.device.available()`: devices, linear solvers, what Automatic picks), the others greyed out with the reason (e.g. Slicer running under Rosetta: no mps). Show next to it what the run will use (device, float32 / float64, linear solver: `predict.run` summary `solver_stats` / the core's setup log line) and that on mps the assembly is float32 (results within ~1e-5 mm of float64). Optional: an advanced "Linear solver: Automatic | SuperLU symmetric | SuperLU" (no UMFPACK in Slicer: GPL, no wheels).
- [ ] **float32 / mps** (`solver.options.dtype`, 2026-12-09/10, results 7j): forward checked (server cuda: karl04, patient_2, karl08, ≤ 5e-5 mm at `newton_tol` 1e-6, now the float32 floor; Mac M2 mps: 1.2e-5 mm). Still to do: a float32 `fitE` + leave-one-out against `fitE_on003` / `loo_on003` (the Mac standard is now mps float32: the colleague's fits run in float32); karl23 from rest with a finer load path (`solver.load_steps=16 solver.min_load_step=0.00390625`); a looser `newton_tol` in float64 (`tol_*_f64.txt`).
- [ ] Platform standard (2026-12-10): run it once on the server (`linear_solver` null must still pick cuDSS, `solver_stats.linear_fallbacks` 0) and in Slicer on a Mac (mps + SuperLU symmetric) and on Windows / Linux (cpu + SuperLU symmetric, or Pardiso if installed).
- [ ] Future tests: a surface remesh without pyacvd (Netgen's STL remesh or gmsh, GPL) if pyacvd breaks in Slicer (different surface nodes: the calibration must be redone).

## Towards the GNN

Design agreed with the user (2026-12-09/10); no code yet. The detailed implementation plan (separate repository) is [GNN_PLAN.md](GNN_PLAN.md).

- **Data.** Train on public CT datasets (CT + lungs + airways / vessels, even lobes), test on the 16 cohort patients (against the FEM and against their real collapsed lungs; the cohort's "inflated lung" is the pneumothorax cavity, the public ones real inflated lungs: a domain gap to keep in mind). Each public CT gives two lungs. Per lung, once, offline: `geometry` → `hilum` (the three trees, as now) → `fem_setup` → `ct` (inflated mode, never run on a real preoperative CT: the first public cases check it).
- **Samples from the forward model only, no fits** (the calibrated model of `predict.run`). The list of lungs is static (the training config gives their folders); the training starts the generator workers itself, which solve random configs (loads, positions) while it trains and keep every run in an on-disk cache (one file per run): new samples all the time without idling the GPU, nothing solved twice, a restart or the next experiment reuses the cache (user, 2026-12-11; GNN_PLAN.md 4, 5b). A sample ≈ 1200 nodes × 3 ≈ 15 KB, the mesh once per lung. Failed runs keep their converged frames and are counted, per region of the parameter space.
- **Network input = what the FEM sees:** geometry, node type (clamped / surface / interior), wall (smoothed distance and normal), φ, ν, and the load from `LoadModel`: q = q0 + s_g·hn per surface node (q0 = p0/E, s_g = ρ̄gL/E, dimensionless) and the body force per node, with the two gravity directions and `turn` as global features. Then every frame of a run (load fraction k/N) is a valid sample. The user's input (collapse % or pressure, position) is converted outside the network: pressure → q0 = p0/E with E 1200 Pa; % → E rule + q0 rule (`rules.json`; check the collapse % this gives against `find_q0`). Output: nodal displacement, u = 0 imposed on the clamped nodes; the collapse % is computed from it.
- **Gravity as in the FEM** (user): the CT position (`reference`), the collapse position and `turn` change q and the body force exactly as in `LoadModel`. Sample continuous gravity directions (tilts around supine / lateral / prone, Trendelenburg), not only the four named positions. The calibration is supine → supine only: the other positions are the model extrapolated.
- **Lobes:** kept in the data, not used (the FEM is one body, METHODOLOGY.md assumption 7).
- [ ] Open (user): sampling ranges of q0 / s_g (or collapse % and E), ν fixed 0.30 or varied, the positions; the emphysema yes / no of the public CTs (now a visual reading: an automatic rule, e.g. an LAA% threshold, once their LAA% distribution is known); which datasets.
- [ ] Generator (per-lung preparation + worker pool + run cache) and the Dataset / DataLoader of GNN_PLAN.md 5b.
- Evaluation protocol (2026-12-11, GNN_PLAN.md 3.2, 9, 12): splits by patient (both lungs of a CT together) and leave-one-dataset-out; surrogate vs FEM and pipeline vs reality reported apart; in the prediction test on the cohort the E rule is leave-one-out and q0 comes from a GNN search on the collapse % (as `loo_on003` with `find_q0`); the generator's sampling uses fixed ranges, not the cohort's rules (Sobol per lung); learning curves on the number of patients; the left / right mirror off by default, an ablation (an anatomical hypothesis, user).
- [x] **In this repository** (user, 2026-12-11: the physics stays in `eurelaps_lung`; the GNN repository `eurelaps-gnn` depends on it by git tag, not a fork; GNN_PLAN.md 8, 14.1): `eurelaps_lung/fem/torch_physics.py` (2026-12-11) = the FEM's full residual in torch (`CollapseResidual`: material, pressure, barrier, body force, smooth-field wall; `jacobi_scale`, `diagnostics`, `barrier_floor`; `TorchWallField`), mesh from `nodal.mesh_arrays` (extracted from `NodalSolver`); `tests/test_torch_physics.py` (Mac env `lungfem`): = the torch core's residual to 1e-14 at and away from equilibrium, autograd derivative = the core's tangent to 4e-14, free residual at the FEM solutions 6e-10 to 2e-7 of the pressure forces. Two float32 bugs fixed on 2026-12-11 (found by the GNN repository's loss tests; GNN_PLAN.md 8): the wall field read TorchFEM's centred coordinates against its absolute origin, and its stencil could leave the grid; tests `test_float32`, `test_wall_field_out_of_grid`.
- [x] GNN repository started (2026-12-11): `Lung_GNN` (package `eurelaps_gnn`), the old content removed; status in its NEXT.md.
- [ ] Release 0.5.0 (version in `pyproject.toml` and `eurelaps_lung/__init__.py`, tag `v0.5.0`): the user's commit. Optional: the same test on the server GPU (`device="cuda"`, float32 for the training) against float64.
- Finding (2026-12-11): J is not monotonic along a scaled displacement (rotations): 0.9 × a converged state of karl04 (c3_supine_E700) puts 9 tets below φ, noise of 0.005 mm on it a few more. A GNN prediction close to the FEM's can be inadmissible for the FEM: `CollapseResidual.diagnostics` and `barrier_floor` exist for that (GNN_PLAN.md 7.3).
- [ ] `eurelaps-gnn` uses JSON configs with the conventions of this repository (`--config`, `--set`, unknown keys refused, `config_used_*.json`); its per-lung configs are `eurelaps_lung` configs (GNN_PLAN.md 15b).
- [ ] Experiments (same fixed per-patient test set): (1) data loss only (MSE on U); (2) data + physics loss (residual normalised per node); (3) physics only (residual; load curriculum, J > 0 check; no energy form for a non-uniform follower load). Metrics: U error (mm), collapse % error, ASSD against the real collapsed lungs.
- [ ] Trainable physical parameters in front of the frozen GNN, fitted to the 16 real collapsed lungs by gradient (not against the FEM data: there they are fixed): q0 and s_g per patient (= `main_fit.py`, to compare), then the rule coefficients (= `main_calibrate.py`, leave-one-out), then possibly a network proposing a load correction (physics change: to agree first). Only within the trained load ranges.
- [ ] Engine: **PhysicsNeMo** (user, 2026-12-11; pinned version): `MeshGraphNet` / `BiStrideMeshGraphNet` first, then a comparison with neural operators (GINO from `neuraloperator` on the `wall_grid` signed distance, Transolver, DeepONet; GNN_PLAN.md 7.4); a plain torch copy of the chosen model for Slicer. MONAI Physio (2026.12.0) trains on PCA shape parameters on one template mesh: not usable as is (per-patient Netgen meshes); a reference. In a conda env of its own, not `lungfem` (torch 2.11 / CUDA ≥ 12.8).
- [ ] More real inflated + collapsed pairs: the only data that test the model, not the surrogate.

## Limitations and future developments

Not tasks: what the model leaves out, for the discussion of a paper and a later project.

- **Missing load on karl10, karl18, karl23** (E at a bound, leave-one-out +1.7 to +6.0 mm over the fit in v3): first after their re-segmentation; then in Slicer where the fit misses (medial / diaphragmatic / dorsal) and which load would explain it (mediastinum, diaphragm). A physics change: to agree first.
- **Compression barrier per element:** φ per element from the inflated CT of a new patient (density and emphysema per tetrahedron); the trapped fraction r per patient, or higher inside bullae.
- **Deformable wall and anatomical clamp:** a wall stiffness per part of the cavity (ribs high, diaphragm / mediastinum low); the lung clamped at the hilum and along the pulmonary ligament. Both need a recalibration.
