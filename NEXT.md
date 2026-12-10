# Next steps

Open tasks only. Methods in [METHODOLOGY.md](METHODOLOGY.md), results and the evidence behind past decisions in [analysis/results.md](analysis/results.md), code in [CLAUDE.md](CLAUDE.md). What was done is in the git history (`git log -- NEXT.md`; the long version before the 2026-11-19 cleanup: `git show 8cc1308:NEXT.md`).

**Goal.** A FEM model of the lung collapse in VATS, calibrated on the patients (inflated cavity + collapsed lung from one CT), used (1) to predict the collapse of a new lung from its inflated CT (3D Slicer extension) and (2) to generate the training data of a GNN surrogate.

## Live surgery simulation (from Domenico's branch `exp/live-surgery-simulation`, 2026-12-02)

Goal: from the supine CT of a new patient, the collapse in the operating position, to help the surgeon find the tumour early in the collapse. Supine must not change.
- [x] Collapse position: `physics.gravity.turn` "inflated" (default: turned with the lung inflated, then collapsed) / "collapsing" (before); METHODOLOGY.md 3.3, results 5l.
- [x] Tumour (0.4.0): its segment as a closed surface (`inputs.tumour`), passive (material = the parenchyma's), tracked through the run and the sequence; `physics.materials` ready for other materials (METHODOLOGY.md 5.1).
- [x] Slicer extension merged with its branch (tumour input), `physics.materials`, pinned to 0.4.0, surface nodes selectable (extension `main` = its branch).
- [x] Airways and vessels in the mechanics, first version: `model: "accurate"` (branch, 2026-12-08): `inputs.trees`, mesh refined along them (`fem_setup.trees`, Netgen local size), tetrahedra tagged by centroid, a material per tree (`physics.materials.<tree>`, E absolute), torch core; METHODOLOGY.md 3.4.2, results 5n. **Not merged in main yet**: the points below first (Edoardo and Domenico, 2026-12-09).

### Model accurate: before the merge

- [x] **One path for the structures inside the lung** (2026-12-09). The trees are structures like the tumour: `inputs.airways` / `arteries` / `veins` (`inputs.trees` and the `model` key gone), `physics.materials.<structure>` = `"parenchyma"` (passive, tracked) or a material of its own (mesh refined, tetrahedra tagged with label = index in `config.STRUCTURES` + 1), all through `fem/structures.py` (`mesh`, `tag`, `setup_mismatch`, `solver_materials`, `check_problem`, `load`, `write_state`, `write_frames`); `cfg.model` = accurate when a given structure has its own material. The tumour gets its own material (compact rule for its mesh: h = R / 3), the trees are written with each run and sequence (cut to the lung). karl01: fast bit-identical, accurate the same mesh and collapse (results 5n). `predict.run(structures=, model=, materials=)`, `--airways --arteries --veins --model`; `predict.STRUCTURE_MATERIALS` placeholders (tumour 5× too).
- [x] **Results 5n: say what the ASSD shows** (2026-12-09): written there.
- [ ] **Airway material = the lumen.** The airway segment is the lumen (air), rasterised as a solid cylinder: the literature E of the bronchial wall does not apply as is. Use an effective stiffness of the filled tube (wall thickness / radius), or tag only a shell (the wall) around the lumen. Vessels: lumen full of blood, nearly incompressible, so the solid with nu 0.45 is closer.
- [ ] **Decide (Edoardo, Domenico): trees' E absolute or relative to the parenchyma.** Absolute (now): physical (a bronchial wall is not stiffer because the parenchyma is), needs the Jacobian term of the ratio for the E fit, and the accurate rule holds only for those tree materials. Ratio: the E fit works as it is, one rule for any ratio, but not physical. Suggested: absolute, if the literature values are reliable.
- [ ] Literature E and nu of airways (effective, see above), arteries, veins (placeholders in `predict.STRUCTURE_MATERIALS`); the tumour's too.
- [ ] Fit of E with the trees (with E absolute: the Jacobian term of E_tree / E).
- [ ] Speed (~4 s per Newton iteration at 50 k tets, a fit of 10–20 solves = hours per patient on CPU). Done 2026-12-09: the cost was SuperLU's factorisation, not torch; symmetric ordering + modified Newton (`linear_ordering`, now `linear_solver: "superlu_sym"` from main's platform standard, and `newton_reuse`, set by model accurate): one solve 258 → 129 s on 2 cloud cores (results 5n). Left: rerun karl01 accurate after the merge of main (auto picks umfpack on a Mac with it, superlu_sym elsewhere; mps float32 on a Mac), and compare `newton_reuse_max` 0 (as measured) with main's cap 4 (on the fast model the cap was needed: results 7j); reuse the factorisation across load steps; GPU (cuDSS) on the server; coarser tree sizes (a modelling choice).
- [ ] Tree segmentations of all the cohort patients (which exist?).

### Model accurate: tests (server, GPU), in this order

- [ ] **Trees in the inflated lung from the v3 fits** (Edoardo, server): `scripts/trees_to_inflated.py` on FEM_v3_HD / FEM_v3_CZ, run `fitE_on003` (the method of the v2 samples: karl01 v2 reproduced, results 5n). The inputs of T0–T4.
- [ ] **T-1, mesh of the vessels (before T0).** Today less than one element across a vessel (results 5n: 4.3 mm obtained for 2.2 asked). Two ways to compare: (a) the size imposed in the whole volume of the vessels, levels 2 / 1.5 / 1 mm (karl01: 0.1 / 0.2 / 0.6 M tets); (b) Edoardo's idea: the centerlines (from the surfaces, e.g. VMTK / Slicer's Extract Centerline) to drive Netgen (size along the centreline with its radius, or the vessels as their own subdomains). Convergence study on karl01 and 2–3 patients: collapse %, lung surface, tumour and vessel displacements at fixed pressure; keep the coarsest mesh within ~1 mm and ~1 point of collapse.

Separate the two effects: the finer mesh and the stiff trees.

- [ ] **T0, the mesh alone.** Fit of E and q0 on the 16 patients with the accurate mesh and the trees with the parenchyma's material. How much E and q0 change from the discretisation only (karl01: +0.4 points of collapse at the same pressure). Small: the fast mesh is fine and what changes later is the materials'.
- [ ] **T1, inflated trees.** Pull-back of each patient's trees through its v3 fit (`fitE_on003`): the trees segmented on the pneumothorax CT, located in the fitted (collapsed) tetrahedra, moved back to the inflated ones.
- [ ] **T2, accurate fit** with the literature materials, the 16 patients: E and q0 against model fast (the fast E is an effective E that includes the trees: the parenchyma's E should come out lower), and the surface ASSD at equal fit.
- [ ] **T3, iterate the pull-back.** Pull back again through the accurate fit's deformation, fit again, until the inflated trees stop moving. Removes the circularity (the inflated trees made by the model without trees). Below 1 mm after the first iteration: the circularity was negligible.
- [ ] **T4, accurate rule + leave-one-out.** A rule per model in `rules.json` (`fast` = today's, unchanged; `accurate`), the accurate one recording the tree materials it was fitted with and refused with others (new literature values = recalibrate). LOO error accurate vs fast, same metric: does the model accurate predict better? If T2 shows no gain on the surface, its only gain is inside (tumour, vessels), which T4 cannot validate: think twice before the full LOO.
- [ ] **What the re-collapsed trees measure.** Pull back and collapse with the same model: the segmented trees come back by construction (a code check). With the accurate fit (T3): how much the model accurate moves the trees from the fast one (consistency, not validation). With the LOO prediction (T4, collapse from the rule): distance to the trees segmented on the collapsed CT, almost a ground truth but optimistic (the inflated trees were pulled back from that same collapsed CT): report it as such.
- [ ] **Ground truth of the trees: patient_6** (inflated 6_1 and collapsed 6_3, see Data): the trees segmented on both, the inflated ones as input, the collapsed ones as the target (centerlines, bifurcations), no pull-back. The only real test of the trees' positions.

### Model accurate: after

- [ ] Slicer extension: Fast / Accurate choice; airways / arteries / veins passed to the mechanics too (today only to the hilum: `inputs.<tree>` pruned to the lung); load their frames like the tumour's; warn about the time of accurate. Pin the package version that has it.

## Server runs

**Current reference: campaign v3** (2026-12-02/03, analysis/results.md 7g–7h): `FEM_v3_{HD,CZ}/<p>`, Netgen setups by the pipeline, hilum on the inflated lung, compression barrier onset 0.03; runs `fitE_on003` / `loo_on003`, rule `calibration/E_v3_on003.json` = the built-in rule of the package 0.3.0 (tag `v0.3.0`); 0.3.1 (tag `v0.3.1`, extension pinned to it) adds only the collapse position turned inflated (`physics.gravity.turn`), same rule. `FEM_v2` stays as the reference of the old calibration.

- [ ] **Before v4: the GPU path of the torch core** (2026-12-10, `DeviceTangent`, option `solver.device_tangent`): barrier and CSR values on the GPU, one cuDSS analysis per run; Mac: `tests/test_device_tangent.py` (cuDSS replaced by scipy). To check on the server: the nvmath calls (kept analysis, `reset_operands`), the 10 mm pilot fits reproduced (`compare_runs.py`), the time at 3.5 / 2.5 mm against the pilot (results 7k).
- [ ] **Campaign v4: the v3 model on a finer volume mesh** (no vessels; the base of model accurate): mesh pilot done (results 7k: E at 10 mm is 10–16 % below 2.5 mm, ASSD unchanged). Chosen 3.5 mm (user, 2026-12-10); configs updated (`FEM_v4_{HD,CZ}/<p>`, `max_solve_s` 1800). To run: setups, `fitE_v4` / `loo_v4`, rule `calibration/E_v4.json`, compared with v3. The fast prediction stays on 10 mm with the v3 rule. Model accurate: parenchyma at the same `mesh_size_mm` as v4 (3.5) + the local refinement at the vessels, so that the change of E is the vessels' and not the mesh's (Domenico's karl01 mesh: parenchyma median 5.1 mm = E ~3.5–7 % low); check whether the 480-node surface limits the grading at the hilum (vessel elements 4.3 mm for 2.2 asked, results 5n).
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
- **Samples from the forward model only, no fits** (the calibrated model of `predict.run`). The solves are generated continuously (random loads and positions) into an on-disk buffer that the training reads: new samples all the time without idling the GPU, nothing solved twice (a sample ≈ 1200 nodes × 3 ≈ 15 KB, the mesh once per lung). Failed solves are dropped but counted, per region of the parameter space.
- **Network input = what the FEM sees:** geometry, node type (clamped / surface / interior), wall (smoothed distance and normal), φ, ν, and the load from `LoadModel`: q = q0 + s_g·hn per surface node (q0 = p0/E, s_g = ρ̄gL/E, dimensionless) and the body force per node, with the two gravity directions and `turn` as global features. Then every frame of a run (load fraction k/N) is a valid sample. The user's input (collapse % or pressure, position) is converted outside the network: pressure → q0 = p0/E with E 1200 Pa; % → E rule + q0 rule (`rules.json`; check the collapse % this gives against `find_q0`). Output: nodal displacement, u = 0 imposed on the clamped nodes; the collapse % is computed from it.
- **Gravity as in the FEM** (user): the CT position (`reference`), the collapse position and `turn` change q and the body force exactly as in `LoadModel`. Sample continuous gravity directions (tilts around supine / lateral / prone, Trendelenburg), not only the four named positions. The calibration is supine → supine only: the other positions are the model extrapolated.
- **Lobes:** kept in the data, not used (the FEM is one body, METHODOLOGY.md assumption 7).
- [ ] Open (user): sampling ranges of q0 / s_g (or collapse % and E), ν fixed 0.30 or varied, the positions; the emphysema yes / no of the public CTs (now a visual reading: an automatic rule, e.g. an LAA% threshold, once their LAA% distribution is known); which datasets.
- [ ] Generator (per-lung preparation + continuous solve buffer) and the PyG `Data` layout.
- [ ] Torch versions of the wall penalty (`wall_field.penalty`, tricubic B-spline field) and of the compression barrier (`nodal.barrier_terms`), checked against the FEM (residual at the FEM solution ≈ `newton_tol`): without them `TorchFEM.residual` is not zero where the lung touches the wall or reaches the limit, and experiments 2–3 would fight the data.
- [ ] Experiments (same fixed per-patient test set): (1) data loss only (MSE on U); (2) data + physics loss (residual normalised per node); (3) physics only (residual; load curriculum, J > 0 check; no energy form for a non-uniform follower load). Metrics: U error (mm), collapse % error, ASSD against the real collapsed lungs.
- [ ] Trainable physical parameters in front of the frozen GNN, fitted to the 16 real collapsed lungs by gradient (not against the FEM data: there they are fixed): q0 and s_g per patient (= `main_fit.py`, to compare), then the rule coefficients (= `main_calibrate.py`, leave-one-out), then possibly a network proposing a load correction (physics change: to agree first). Only within the trained load ranges.
- [ ] Engine: PyTorch Geometric or PhysicsNeMo `MeshGraphNet` (any mesh). MONAI Physio (2026.12.0) trains on PCA shape parameters on one template mesh: not usable as is (per-patient Netgen meshes); a reference. In a conda env of its own, not `lungfem` (torch 2.11 / CUDA ≥ 12.8).
- [ ] More real inflated + collapsed pairs: the only data that test the model, not the surrogate.

## Limitations and future developments

Not tasks: what the model leaves out, for the discussion of a paper and a later project.

- **Missing load on karl10, karl18, karl23** (E at a bound, leave-one-out +1.7 to +6.0 mm over the fit in v3): first after their re-segmentation; then in Slicer where the fit misses (medial / diaphragmatic / dorsal) and which load would explain it (mediastinum, diaphragm). A physics change: to agree first.
- **Compression barrier per element:** φ per element from the inflated CT of a new patient (density and emphysema per tetrahedron); the trapped fraction r per patient, or higher inside bullae.
- **Deformable wall and anatomical clamp:** a wall stiffness per part of the cavity (ribs high, diaphragm / mediastinum low); the lung clamped at the hilum and along the pulmonary ligament. Both need a recalibration.
