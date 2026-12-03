# Next steps

Open tasks only. Methods in [METHODOLOGY.md](METHODOLOGY.md), results and the evidence behind past decisions in [analysis/results.md](analysis/results.md), code in [CLAUDE.md](CLAUDE.md). What was done is in the git history (`git log -- NEXT.md`; the long version before the 2026-11-19 cleanup: `git show 8cc1308:NEXT.md`).

**Goal.** A FEM model of the lung collapse in VATS, calibrated on the patients (inflated cavity + collapsed lung from one CT), used (1) to predict the collapse of a new lung from its inflated CT (3D Slicer extension) and (2) to generate the training data of a GNN surrogate.

## Server runs

**Campaign v3 (decided 2026-12-02): recalibrate from scratch** in a new output tree `FEM_v3_{HD,CZ}/<p>` (the configs' `output_dir`), with the Netgen setups made by the pipeline, the hilum on the inflated lung (`hilum.lung: "inflated"`, as the prediction) and the compression barrier in the model (`physics.barrier: {"phi": "ct"}`, user: part of the calibration, not a separate run). `FEM_v2` stays as the reference of the old calibration (gmsh / collapsed hilum, no barrier). It replaces the old to-dos: `init_output_dir.py`, copying the `FEM_v2_netgen_*` setups, the refit with the inflated hilum, C1, and the check of `geometry` + `fem_setup` in a fresh folder.

- [x] `ct` step on the Mac (env `lungct`, 2026-12-02): `results/FEM_v3/<p>/ct/ct_values.json`, same values as `analysis/ct_density.csv`; φ 0.09–0.52; the observed volume ratio is above φ by ≥ 0.15 on all but patient_2 (0.138 vs φ 0.114). These are the reference for the server run.
- [x] V1 setup (2026-12-02): `JOBS=4 bash scripts/run_all.sh -- --steps check_inputs geometry hilum fem_setup`, 16 / 16 exit 0 (karl04: 1185 volume nodes, no-deformation error 19.02 mm). Still to check: the hilum warnings (karl17 ring 76 mm, karl20 veins ring: results 7e).
- [x] V0 `ct` step on the server (2026-12-02; the first V2 had failed on all 16: no `ct_values.json`, barrier pending): `inputs.ct` = `.../{HD,CZ}_dataset/raw/` (md5 equal to the Mac files; read with itk 5.4.7, no SimpleITK in `lungfem`), `run_all.sh -- --steps ct`: density and LAA% equal to the Mac values on all 16.
- [x] V2 calibration with the barrier (`fitE` / `loo`, `calibration/E_v3.json`) and V4 without (`fitE_nobar` / `loo_nobar`, `E_v3_nobar.json`), 2026-12-02: analysis/results.md 7g. Inflated hilum: small cost (karl17 aside); barrier: −0.9 / −1.2 mm on karl19 / karl23, but with onset 0.1 patient_2 goes to the E bound and its leave-one-out fails.
- [x] Barrier onset (user, 2026-12-02): 0.03 in the 16 configs, after `fitE_on003` on patient_2, karl19, karl23 (results 7g).
- [x] V5 calibration with onset 0.03 (`fitE_on003` / `loo_on003`, `calibration/E_v3_on003.json`, 2026-12-02): 13 in the rule (23–86 %), 3.5183 − 0.013229 c, sd 0.180; patient_2's leave-one-out stopped at volume 0.144 for 0.137 (`find_q0` steps too small near the limit: fixed, `tests/test_steps.py::test_find_q0_near_compression_limit`).
- [ ] Rerun the leave-one-out only: `python main_calibrate.py --configs configs/*.json --fit E --fit-run fitE_on003 --loo-run loo_on003 --skip-fit --jobs 4 --out calibration/E_v3_on003.json`; then results 7g. Then the package / prediction default must get the same barrier (onset 0.03; the code default is 0.1).
- [ ] **karl17 hilum on the inflated lung** (airways ring 76 mm, veins 57 mm from the hilum): look at `FEM_v3_HD/karl17/hilum/rings.vtp` + `hilum_anchor.mrk.json` in Slicer; fix the ring choice or accept it as a case where the extension must warn.
- [ ] V3 tables: `python scripts/summarize_runs.py /home/jovyan/Dataset_Lungs/{HD_dataset/FEM_v3_HD,CZ_dataset/FEM_v3_CZ} --runs fitE loo fitE_nobar loo_nobar --out analysis/runs_v3.csv` (download it to the Mac).
- [ ] Then (user): make the chosen v3 rule file the default (`--collect --make-default`, new package version). **Since the rule is calibrated with the barrier, the prediction must use it too**: `predict_default.json` gets the barrier, so a prediction needs the CT values (density, emphysema yes / no + LAA%) — the Slicer extension must provide them.
- [ ] Compression barrier, after V2 (METHODOLOGY.md 3.4.1, analysis/results.md 5j–5k):
  - C2: the model's collapsed density ρ̄₀ / J by antero-posterior thirds against the CT (results 5e: posterior / anterior 1.1–2.4).
  - C3: surgery, `physics.collapse={"p0_Pa": 1600}` (12 mmHg) with the barrier, supine and lateral decubitus (operated side up), E 0.7 / 1.2 / 2 kPa, on karl06, karl04, karl08, patient_2: convergence, final volume against φ, shape against E. If the shape hardly depends on E, the pressure-driven mode uses one E (~1.2 kPa).
  - C4: karl08, karl17 with `physics.emphysema=false`: how much the trapped air changes the final volume.
- [ ] Checks of the entry points not yet run on the server: `main_predict.py --collapse` on a config with `inputs.collapsed: null` in a fresh `output_dir`; the regions fit with the new code.

## Data

- [ ] **Re-segment** (results 5h, labelmaps `results/<p>/qa_segmentation.nrrd`; `04_Data/Patients_status.xlsx`, column "Segmentation check"): karl10 collapsed lung (heart / mediastinum inside); karl17, karl24 (and karl18) cavity base (diaphragm / abdomen inside); karl23 contralateral (right) lobes (dark clusters outside the lung). Then on the server `check_inputs geometry hilum fem_setup`, `fit_final`, `pred`; locally `scripts/ct_density.py --config ... --write-config`; recalibrate the E rule if a patient enters the E bounds.
- [ ] Decide (user): the pleural effusion of patient_1 and patient_2: leave it in the cavity, or remove it from the wall.
- [ ] **patient_6, the only real inflated / collapsed pair:** segment the left pleural cavity of `patient_6_3`; rigid registration 6_1 → 6_3 (right lung / airways). It measures the error of using the cavity as the reference (true collapse %, cavity vs true lung volume and shape) and gives one more patient.
- [ ] karl21: segment the left cavity and the collapsed lung (the CT exists).
- [ ] Emphysema: the phase of the CTs (inspiration or not: LAA% depends on it).

## Model

- [ ] The missing load on karl10, karl18, karl23 (E at a bound, prediction +2.6 to +4.7 mm): first after their re-segmentation; then in Slicer where the fit misses (medial / diaphragmatic / dorsal) and which load would explain it (mediastinum, diaphragm). A physics change: to agree first.
- [ ] Barrier, later: φ per element from the inflated CT of a new patient (density and emphysema per tetrahedron); the trapped fraction r per patient, or higher inside bullae.
- [ ] Optional: trapped air by approximate lobe from the airways (centerline with lobe labels from a Slicer extension, `Input_Data/<p>/`): partition the collapsed lung by the nearest labelled centerline point, air fraction per lobe from the HU, compare with the fit error map. Analysis only.
- [ ] Check the rotation in the collapse sequences where the collapse is large (karl23 73°, patient_2 44°, patient_1 34°, karl04 32°; median 11°).
- [ ] Later: deformable wall (stiffness per part of the cavity: ribs high, diaphragm / mediastinum low); anatomical clamp (hilum + pulmonary ligament).
- [ ] Decide: `fit.best_by` default (`rms` now).

## 3D Slicer extension and package

- [ ] Add to the extension (repository `SlicerEurelapsLung`, prediction only) what was added on 2026-11-19: the compression barrier (`physics.barrier`), emphysema yes / no (a user input) with its volume from the CT, the CT density (`scripts/ct_density.py` logic on the inflated CT), the pressure-driven mode (`p0`, 12 mmHg) with a fixed E, the lateral decubitus position.
- [ ] Tag the package version the extension pins (after the barrier changes: a new version), decide whether the repository is public and its license.
- [ ] Open: hilum clamp from the airways only, or the vessels required too (the extension needs them segmented).
- [ ] Future tests: forward in float32 against float64 (needs a `dtype` option in `TorchSolver` and a looser `newton_tol`); a Mac sparse LU against SciPy SuperLU, only if the linear solve is the bottleneck; a surface remesh without pyacvd (Netgen's STL remesh or gmsh, GPL) if pyacvd breaks in Slicer (different surface nodes: the calibration must be redone).

## Towards the GNN

- [ ] Dataset generator: N loads per inflated lung (the physical load with random E / collapse % / position, plus smooth perturbations), saved as nodes / tets / loads / displacements for PyTorch / PyG.
- [ ] More inflated lungs (contralateral lungs mirrored, public CT datasets with airways and vessels) and, above all, more real inflated + collapsed pairs.
- [ ] GNN surrogate (geometry + load → displacement), tested on the real patients; physics loss from `torch_solver.TorchFEM`. Then, possibly, a network proposing the load from the geometry, trained end to end through it (few degrees of freedom with ~16 patients; validation by leave-one-out).
