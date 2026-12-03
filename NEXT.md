# Next steps

Open tasks only. Methods in [METHODOLOGY.md](METHODOLOGY.md), results and the evidence behind past decisions in [analysis/results.md](analysis/results.md), code in [CLAUDE.md](CLAUDE.md). What was done is in the git history (`git log -- NEXT.md`; the long version before the 2026-11-19 cleanup: `git show 8cc1308:NEXT.md`).

**Goal.** A FEM model of the lung collapse in VATS, calibrated on the patients (inflated cavity + collapsed lung from one CT), used (1) to predict the collapse of a new lung from its inflated CT (3D Slicer extension) and (2) to generate the training data of a GNN surrogate.

## Live surgery simulation (branch `exp/live-surgery-simulation`, 2026-12-02)

Goal: from the supine CT of a new patient, the collapse in the operating position, to help the surgeon find the tumour early in the collapse. Supine must not change.
- [x] Collapse position: `physics.gravity.turn` "inflated" (default: turned with the lung inflated, then collapsed) / "collapsing" (before); METHODOLOGY.md 3.3, results 5l. On main since 0.3.1.
- [x] Checked in Slicer (torch), on the extension's patient: supine identical, lateral and prone as on the Mac (results 5l).
- [x] Tumour tracking in the package (`inputs.tumour`, `--tumour`; passive; METHODOLOGY.md 5.1, results 5m) and in the Slicer extension (its branch `exp/live-surgery-simulation`). Version 0.3.2 on this branch = main 0.3.1 + the tumour; the extension's branch requires it and installs it from this branch.
- [ ] Mesh resolution presets (fast = now / finer), timed on the Mac; supine default unchanged.
- [ ] Airways and vessels in the mechanics: ROI on a mesh refined around the trees pruned at the third branching (elements <= 3 mm there, ~60 k tets: analysis/results.md 5m); first a timing / convergence test of the refined mesh without vessels. Waiting for the pruned trees and the SOFA values.

## Server runs

**Current reference: campaign v3** (2026-12-02/03, analysis/results.md 7g–7h): `FEM_v3_{HD,CZ}/<p>`, Netgen setups by the pipeline, hilum on the inflated lung, compression barrier onset 0.03; runs `fitE_on003` / `loo_on003`, rule `calibration/E_v3_on003.json` = the built-in rule of the package 0.3.0 (tag `v0.3.0`); 0.3.1 (tag `v0.3.1`, extension pinned to it) adds only the collapse position turned inflated (`physics.gravity.turn`), same rule. `FEM_v2` stays as the reference of the old calibration.

- [ ] **karl17 hilum on the inflated lung** (airways ring 76 mm, veins 57 mm from the hilum; also karl20, veins ring): look at `FEM_v3_HD/karl17/hilum/rings.vtp` + `hilum_anchor.mrk.json` in Slicer; fix the ring choice or accept it as a case where the extension must warn. It is the main source of the rule scatter.
- [ ] V3 tables: `python scripts/summarize_runs.py /home/jovyan/Dataset_Lungs/{HD_dataset/FEM_v3_HD,CZ_dataset/FEM_v3_CZ} --runs fitE_on003 loo_on003 fitE_nobar loo_nobar --out analysis/runs_v3.csv` (download it to the Mac).
- [ ] Compression barrier (METHODOLOGY.md 3.4.1, analysis/results.md 5j–5k):
  - C2: the model's collapsed density ρ̄₀ / J by antero-posterior thirds against the CT (results 5e: posterior / anterior 1.1–2.4).
  - C3: surgery, `--p0 1600` (12 mmHg), supine and lateral decubitus (operated side up: `left_lateral` for a right lung), E 0.7 / 1.2 / 2 kPa, on karl06, karl04, karl08, patient_2: convergence, final volume against φ, shape against E. If the shape hardly depends on E, the pressure-driven mode uses one E (~1.2 kPa). Commands ready (2026-12-03), not run.
  - C4: karl08, karl17 with `physics.emphysema=false`: how much the trapped air changes the final volume.

## Data

- [ ] **Re-segment** (results 5h, labelmaps `results/<p>/qa_segmentation.nrrd`; `04_Data/Patients_status.xlsx`, column "Segmentation check"): karl10 collapsed lung (heart / mediastinum inside); karl17, karl24 (and karl18) cavity base (diaphragm / abdomen inside); karl23 contralateral (right) lobes (dark clusters outside the lung). Then on the server `check_inputs geometry hilum fem_setup`, `fit_final`, `pred`; locally `scripts/ct_density.py --config ... --write-config`; recalibrate the E rule if a patient enters the E bounds.
- [ ] Decide (user): the pleural effusion of patient_1 and patient_2: leave it in the cavity, or remove it from the wall.
- [ ] **patient_6, the only real inflated / collapsed pair:** segment the left pleural cavity of `patient_6_3`; rigid registration 6_1 → 6_3 (right lung / airways). It measures the error of using the cavity as the reference (true collapse %, cavity vs true lung volume and shape) and gives one more patient.
- [ ] karl21: segment the left cavity and the collapsed lung (the CT exists).
- [ ] Emphysema: the phase of the CTs (inspiration or not: LAA% depends on it).

## Model

- [ ] The missing load on karl10, karl18, karl23 (E at a bound, leave-one-out +1.7 to +6.0 mm over the fit in v3): first after their re-segmentation; then in Slicer where the fit misses (medial / diaphragmatic / dorsal) and which load would explain it (mediastinum, diaphragm). A physics change: to agree first.
- [ ] Barrier, later: φ per element from the inflated CT of a new patient (density and emphysema per tetrahedron); the trapped fraction r per patient, or higher inside bullae.
- [ ] Optional: trapped air by approximate lobe from the airways (centerline with lobe labels from a Slicer extension, `Input_Data/<p>/`): partition the collapsed lung by the nearest labelled centerline point, air fraction per lobe from the HU, compare with the fit error map. Analysis only.
- [ ] Check the rotation in the collapse sequences where the collapse is large (karl23 73°, patient_2 44°, patient_1 34°, karl04 32°; median 11°).
- [ ] Later: deformable wall (stiffness per part of the cavity: ribs high, diaphragm / mediastinum low); anatomical clamp (hilum + pulmonary ligament).
- [ ] Decide: `fit.best_by` default (`rms` now).

## 3D Slicer extension and package

- [ ] Run the extension self-test in Slicer (Developer mode → Reload and Test) with 0.3.0, and time a real prediction on the Mac (karl04: give the collapsed lung, the cohort CTs are pneumothorax CTs; or density 85 / emphysema 7.3 % by hand). torch on the server CPU was ~300× slower than the GPU (results 7h), probably the container's threads.
- [ ] The inflated-lung CT mode (`ct` step without the collapsed lung) has never seen a real preoperative CT: check it when one is available.
- [ ] Decide whether the repositories are public and their license.
- [ ] Open: hilum clamp from the airways only, or the vessels required too (the extension needs them segmented).
- [ ] Future tests: forward in float32 against float64 (needs a `dtype` option in `TorchSolver` and a looser `newton_tol`); a Mac sparse LU against SciPy SuperLU, only if the linear solve is the bottleneck; a surface remesh without pyacvd (Netgen's STL remesh or gmsh, GPL) if pyacvd breaks in Slicer (different surface nodes: the calibration must be redone).

## Towards the GNN

- [ ] Dataset generator: N loads per inflated lung (the physical load with random E / collapse % / position, plus smooth perturbations), saved as nodes / tets / loads / displacements for PyTorch / PyG.
- [ ] More inflated lungs (contralateral lungs mirrored, public CT datasets with airways and vessels) and, above all, more real inflated + collapsed pairs.
- [ ] GNN surrogate (geometry + load → displacement), tested on the real patients; physics loss from `torch_solver.TorchFEM`. Then, possibly, a network proposing the load from the geometry, trained end to end through it (few degrees of freedom with ~16 patients; validation by leave-one-out).
