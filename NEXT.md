# Next steps

Open tasks only. Methods in [METHODOLOGY.md](METHODOLOGY.md), results and the evidence behind past decisions in [analysis/results.md](analysis/results.md), code in [CLAUDE.md](CLAUDE.md). What was done is in the git history (`git log -- NEXT.md`; the long version before the 2026-11-19 cleanup: `git show 8cc1308:NEXT.md`).

**Goal.** A FEM model of the lung collapse in VATS, calibrated on the patients (inflated cavity + collapsed lung from one CT), used (1) to predict the collapse of a new lung from its inflated CT (3D Slicer extension) and (2) to generate the training data of a GNN surrogate.

## Model with the trees and live surgery simulation

Goal: from the supine CT of a new patient, the collapse in the operating position, to help the surgeon find the tumour early in the collapse. Supine must not change.

Done (2026-12-02 → 12-13; METHODOLOGY.md 3.3, 3.4.2, 5.1; analysis/results.md 5l, 5n, 7n, 7o): the collapse position (`physics.gravity.turn`), the tumour (passive, tracked), the trees pulled back to the inflated lung, the conforming trees (X0), the centrelines (abandoned), the trees as a volume fraction (F1–F3), the decision (fraction 100×, karl10 out of the rule), the continuation in E of the forward, one model per calibration (`predict.MODEL_PRESETS`: fast / fraction / conforming, release 0.6.0), Domenico's branches aligned, the Slicer extension on 0.6.0 (Fast / Accurate = fraction).

- [ ] **F4, operating room with the trees** (patients with a tumour segment): prediction at the collapse % and at 12 mmHg (`--p0 1600`) with the model fraction + passive tumour (`inputs.tumour`); tumour displacement, depth, path against the model fast.
- [ ] **Ground truth of the trees: patient_6** (inflated 6_1 and collapsed 6_3, see Data): the trees segmented on both, the inflated ones as input, the collapsed ones as the target (centerlines, bifurcations), no pull-back. The only real test of the trees' positions (the leave-one-out tests only the lung surface).
- [ ] The tumour's own material (today passive: no calibration): only with literature values and a check that it changes the tumour's path.

## Server runs

**Current references** (0.6.0): model fast = campaign v3 (`FEM_v3_{HD,CZ}`, 10 mm, `fitE_on003` / `loo_on003`, `data/rules.json`; analysis/results.md 7g–7h); model fraction = `FEM_v4_vessels_{HD,CZ}` (3.5 mm, `fitE_frac100` / `loo_frac100b`, `data/rules_fraction.json`; results 7o); model conforming = the same folders, `fitE_r100` / `loo_r100b`. Campaign v4 (3.5 mm, no trees, `calibration/E_v4.json`, results 7m) is the trees' baseline. `FEM_v2` stays as the reference of the old calibration.

- [ ] **karl17 hilum on the inflated lung** (airways ring 76 mm, veins 57 mm from the hilum; also karl20, veins ring): look at `FEM_v3_HD/karl17/hilum/rings.vtp` + `hilum_anchor.mrk.json` in Slicer; fix the ring choice or accept it as a case where the extension must warn. It is the main source of the rule scatter.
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
- [ ] **float32 / mps** (`solver.options.dtype`, 2026-12-09/10, results 7j): forward checked (server cuda: karl04, patient_2, karl08, ≤ 5e-5 mm at `newton_tol` 1e-6, now the float32 floor; Mac M2 mps: 1.2e-5 mm). Still to do: a float32 `fitE` + leave-one-out against `fitE_on003` / `loo_on003` (the Mac standard is now mps float32: the colleague's fits run in float32); karl23 from rest with a finer load path (`solver.load_steps=16 solver.min_load_step=0.00390625`); a looser `newton_tol` in float64 (`tol_*_f64.txt`).
- [ ] Platform standard (2026-12-10): run it once on the server (`linear_solver` null must still pick cuDSS, `solver_stats.linear_fallbacks` 0) and in Slicer on Windows / Linux (cpu + SuperLU symmetric, or Pardiso if installed); Slicer on a Mac (ARM, CPU) done 2026-12-13 with 0.6.0.
- [ ] **Accurate (fraction) in Slicer is slow on a Mac** (2026-12-13, karl04 in Slicer 5.13 ARM, CPU + SuperLU: 190 k tetrahedra at 3.5 mm against 4.9 k at 10 mm, the first solve not done after 8 min; fast 1.6 min with the geometry). The cost is the sparse factorisation (Metal does not help: assembly only, float32). Options: (1) Apple Accelerate's sparse solvers (CPU, multithreaded, AMX; no Python binding: a small wrapper; the tangent is not symmetric: QR, or LU if Accelerate has one): benchmark first on karl04's 3.5 mm tangent against SuperLU, integrate as a `linear_solver` in `fem/solvers/device.py` only if ≥ 3–5×; (2) cuDSS (`nvmath-python`) installed by the extension on NVIDIA machines; (3) the fraction calibrated on a coarser mesh (6–7 mm: F3 again on the server, the leave-one-out must stay ~6.5 mm). Also: one complete Accurate run in Slicer (end to end not seen yet).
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
- Finding (2026-12-11): J is not monotonic along a scaled displacement (rotations): 0.9 × a converged state of karl04 (c3_supine_E700) puts 9 tets below φ, noise of 0.005 mm on it a few more. A GNN prediction close to the FEM's can be inadmissible for the FEM: `CollapseResidual.diagnostics` and `barrier_floor` exist for that (GNN_PLAN.md 7.3).
- [ ] `eurelaps-gnn` uses JSON configs with the conventions of this repository (`--config`, `--set`, unknown keys refused, `config_used_*.json`); its per-lung configs are `eurelaps_lung` configs (GNN_PLAN.md 15b).
- [ ] Experiments (same fixed per-patient test set): (1) data loss only (MSE on U); (2) data + physics loss (residual normalised per node); (3) physics only (residual; load curriculum, J > 0 check; no energy form for a non-uniform follower load). Metrics: U error (mm), collapse % error, ASSD against the real collapsed lungs.
- [ ] Trainable physical parameters in front of the frozen GNN, fitted to the 16 real collapsed lungs by gradient (not against the FEM data: there they are fixed): q0 and s_g per patient (= `main_fit.py`, to compare), then the rule coefficients (= `main_calibrate.py`, leave-one-out), then possibly a network proposing a load correction (physics change: to agree first). Only within the trained load ranges.
- [ ] Engine: **PhysicsNeMo** (user, 2026-12-11; pinned version): `MeshGraphNet` / `BiStrideMeshGraphNet` first, then a comparison with neural operators (GINO from `neuraloperator` on the `wall_grid` signed distance, Transolver, DeepONet; GNN_PLAN.md 7.4); a plain torch copy of the chosen model for Slicer. MONAI Physio (2026.12.0) trains on PCA shape parameters on one template mesh: not usable as is (per-patient Netgen meshes); a reference. In a conda env of its own, not `lungfem` (torch 2.11 / CUDA ≥ 12.8).
- [ ] **GNN with the trees:** the stiffness factor per tetrahedron (1 + Σ (k − 1) φ, or φ per tree) as an element feature, from `structure_grid.fraction_scale`; the generator runs the model fraction with its rule; the mesh is 3.5 mm (a larger graph than the fast 10 mm one, to check for the network); the physics loss already supports it (`torch_physics`, option `structure_fraction`). One GNN per model, or the model as an input feature: to decide.
- [ ] More real inflated + collapsed pairs: the only data that test the model, not the surrogate.

## Limitations and future developments

Not tasks: what the model leaves out, for the discussion of a paper and a later project.

- **Missing load on karl10, karl18, karl23** (E at a bound, leave-one-out +1.7 to +6.0 mm over the fit in v3): first after their re-segmentation; then in Slicer where the fit misses (medial / diaphragmatic / dorsal) and which load would explain it (mediastinum, diaphragm). A physics change: to agree first.
- **Compression barrier per element:** φ per element from the inflated CT of a new patient (density and emphysema per tetrahedron); the trapped fraction r per patient, or higher inside bullae.
- **Deformable wall and anatomical clamp:** a wall stiffness per part of the cavity (ribs high, diaphragm / mediastinum low); the lung clamped at the hilum and along the pulmonary ligament. Both need a recalibration.
