# CLAUDE.md

Guidance for Claude Code in this repository. What lives where:

| File | Content |
|---|---|
| [README.md](README.md) | user quick-start: the model, steps, running, viewing |
| [configs/README.md](configs/README.md) | every config key with meaning and range |
| [METHODOLOGY.md](METHODOLOGY.md) | paper-style methods: geometry, physical model, equations, solver, forward and inverse problem, assumptions and what is not modelled, approaches abandoned |
| `*.svg`, `*.png` (root), `scripts/figures/` | the three figures (workflow, physical model with the compression limit, forward / inverse) and the Python that draws them: `cd scripts/figures && python3 workflow.py && python3 model.py && python3 fit.py`, then move the `.svg` to the root and export the `.png` at 2× (`inkscape <f>.svg --export-type=png --export-dpi=192`, Inkscape is on the Mac) |
| [analysis/results.md](analysis/results.md) | results, evidence behind the design choices, problems found |
| [NEXT.md](NEXT.md) | plan and to-do list |
| this file | how to work here, environments, commands, configs, code architecture, implementation notes |

The 3D Slicer extension (prediction only) is a separate repository, `SlicerEurelapsLung`; it installs this package (`eurelaps_lung`, `predict.run`). The design notes of the extension and the plan of the 2026-11-16 rewrite were removed on 2026-11-19 (in git: `git show 8cc1308:SLICER_EXTENSION.md`, `git show 8cc1308:REWRITE_PLAN.md`).

Read them instead of re-deriving, and keep them current: a new result goes in `analysis/results.md`, a method change in METHODOLOGY.md, a decision or task in NEXT.md. The code before the rewrite (regions fit, registration, the earlier versions of every doc including the long step descriptions of this file) is on `v1_version`: `git show v1_version:CLAUDE.md`, `git show v1_version:pipeline/collapse/fit.py`.

## Project

Lung-collapse model for a GNN surrogate of lung collapse in VATS surgery, as the package `eurelaps_lung/` (named by the user, 2026-11-17: Eureka/Archimedes + collapse) (pip-installable: `pyproject.toml`, `eurelaps-lung` 0.1.0; prediction API `eurelaps_lung/predict.py`) with three entry points at the root: `main_fit.py` (one patient), `main_calibrate.py` (cohort → population rule → leave-one-out), `main_predict.py` (inflated lung + collapse % + parameters → collapsed lung). CT segmentations (3D Slicer) → surface meshes → hilum anchor → FEM model of the collapse: an elastic lung clamped at the hilum, loaded by the pleural pressure it loses in the pneumothorax (uniform part + the gradient that carried its weight), inside the chest wall. The model runs **forward** (parameters given → collapsed lung) or **inverse** (parameters fitted to the collapsed CT). The forward runs are the source of the GNN's training data (planned in PyTorch, possibly PyG).

## Working with the user

- The user writes in Italian: answer in Italian. Code, comments, docstrings, READMEs, configs and the docs above are in English.
- **Do not install anything on the Mac** outside the conda env `lungct` (no getfem, warp, torch...): the user allowed `lungct` for image / surface analysis (2026-11-17), without torch. The heavy runs happen on the server; give the user the commands to run there and read the logs they paste back.
- **No commits unless asked.** The user commits themself.
- Before changing physics or defaults, explain the trade-off and let the user decide; implementation details can be decided directly.
- A new or changed config key goes in `eurelaps_lung/config.py`, `configs/README.md` and, if user-visible, `README.md`.
- Only what worked is in this code. The experiments that led nowhere (registration, alignment, still points, point loss, Nelder-Mead, finite-difference fit Jacobian, `wall_update: "newton"`, face wall quadrature, `support_k`, the gravity continuation) were left on `v1_version` on purpose: do not bring them back without asking.

## Environments

| Where | What is there | Use |
|---|---|---|
| Mac (this machine) | base Python with numpy / scipy; **no** pyvista, vtk, itk, netgen, getfem, warp, torch, pytest | editing, `py_compile`, the tests in `tests/`, reading `results/` |
| Mac, conda env `lungct` (`/opt/miniconda3/envs/lungct/bin/python`, created with the user's permission 2026-11-17) | numpy, scipy, SimpleITK + itk (pip wheels: the conda ones clash), vtk 9.7, pyvista, pyacvd 0.5 + netgen-mesher 6.2 (pip, 2026-11-18; gmsh 4.15 also there, no longer used), pykdtree from conda-forge (the pip wheel bundles a second libomp: `OMP: Error #15` in pyacvd), nibabel, scikit-image, pandas, matplotlib; **no** torch, getfem, warp, scikit-learn | image / surface analysis on `Input_CT/` (CTs) and `Input_Data/` (surfaces): `ct_density.py`, `cavity_volumes.py`, `eurelaps_lung.data_io`; the preprocessing steps `check_inputs` → `fem_setup` on `Input_Data/` (`--set data_dir=... output_dir=...`) |
| Server (Jupyter, conda env `lungfem`, `/home/jovyan/Lung_project/lung_collapse`) | GetFEM (MUMPS), warp-lang, torch, nvmath-python (cuDSS), pypardiso; Xeon CPUs (slow) + CUDA GPU (driver CUDA 12; a cuda-bindings 13 warning is harmless) | all pipeline runs and validation scripts |

- **Tests on the Mac:** `python3 tests/<file>.py` (pytest-compatible files, run without it).
  - `tests/stubs.py`: `MagicMock` stand-ins for the heavy libraries, and the test runner.
  - `tests/numpy_core.py`: a numpy Neo-Hookean core on `NodalSolver` (same physics, complex-step tangent). Use it as `"core": "numpy_core:NumpySolver"`. Slow (seconds per solve): give it `max_solve_s`.
  - `tests/sdf_numpy.py`, `tests/fakes.py`: numpy closest point / signed distance, patched over the VTK helpers of `fem/geometry.py`, so that `fit.run` / `forward.run` work end to end.
  - They run on the local `results/karl04_noreg_hilum_wall/fem/setup/problem.npz` (skipped without it); the wall grid (4 mm) is cached in `tests/.cache/`.
- **Server output folders.** Current: `/home/jovyan/Dataset_Lungs/{HD_dataset/FEM_v3_HD, CZ_dataset/FEM_v3_CZ}/<p>/` (the configs' `output_dir` since 2026-12-02), built from scratch by the pipeline (Netgen setup, hilum on the inflated lung, barrier); `inputs.ct` = the server CT `/home/jovyan/Dataset_Lungs/{HD,CZ}_dataset/raw/<p>.nii[.gz]` (same files as `Input_CT/` on the Mac, checked by md5), read with itk (no SimpleITK in `lungfem`). Previous calibration (frozen): `FEM_v2_{HD,CZ}/<p>` (gmsh setups copied by `scripts/init_output_dir.py`, collapsed-lung hilum, no barrier; `FEM_v2_netgen_*` the Netgen comparison). Old code: `.../FEM_fit_{HD,CZ}/<p>_noreg_hilum[_wall]`.
- `results/` on the Mac is a downloaded copy of the old server folders. Old layout: `fem/<run>/result_summary.json`, `best_state.npz`; new layout: `runs/<run_name>/summary.json`, `state.npz`. Check the file dates against the git log before saying which code a run used.

## Commands

```bash
python main_fit.py --config configs/<p>.json                   # the steps of the config (check_inputs .. fit)
python main_fit.py --config configs/<p>.json --steps fit --set physics.E_Pa=1000 run_name=E1000
python main_predict.py --config configs/<p>.json --collapse 50|target | --p0 PA [--E PA, default 1200] [--params calibration/E_fitE.json | --from-fit RUN] [--frames 30] [--run NAME] [--set ...]   # forward; builds geometry/hilum/fem_setup if problem.npz is missing; = python -m eurelaps_lung.predict
python main_calibrate.py --configs configs/*.json --fit E [nu] [--rule E|E_rho|sg_rho] [--density csv] [--fit-run fitE] [--skip-fit] [--no-loo] [--jobs 4] [--collect] [--out FILE] [--make-default]   # per-patient fits -> rule file (E and q0 rules) -> leave-one-out; --make-default: eurelaps_lung/data/rules.json
JOBS=4 bash scripts/run_all.sh [case ...] [-- main_fit.py args]    # configs/<case>.json in parallel; logs_run_all/<case>[_$LOG].txt
python scripts/fit_cohort.py --configs configs/karl*.json --param physics.E_Pa --values 1000 1700 3000 [--jobs 4] [--collect]
python scripts/summarize_runs.py <results folder> [--runs fit E1000] [--out analysis/runs_v3.csv]   # Mac or server; in git: runs_v2.csv, runs_final.csv (v2), runs_v3.csv (campaign v3)
python scripts/cavity_volumes.py --configs configs/*.json [--fit-run fitE_nu30] [--out analysis/cavity.csv]   # cavity vs contralateral lung volume, trachea shift, vs fitted E (server)
python scripts/ct_density.py [--fit-run fitE_nu30] [--out analysis/ct_density.csv]   # lung mass / density from the CT (Input_CT/), Mac env lungct
python scripts/ct_density.py --config configs/<p>.json --ct <file> [--write-config]   # (the pipeline's `ct` step does this from inputs.ct)   # one patient; without a collapsed lung: mean density of the inflated lung (air from the trachea)
python scripts/predict_cohort.py --configs configs/*.json [--params FILE] [--run pred] [--frames 30] [--jobs 4]   # main_predict.py at each patient's own collapse % (built-in E rule or --params)
python scripts/qa_segmentation.py [patient ...]   # Mac env lungct: dense voxels in the collapsed lung, tissue between lung and cavity -> results/<p>/qa_segmentation.nrrd
python scripts/emphysema_map.py [patient ...]   # Mac env lungct: results/<p>/emphysema.nrrd (LAA < -950 HU, both lungs)
# Slicer (Mac): PATIENT = "karl08"; p = r"<repo>/scripts/slicer_emphysema.py"; exec(open(p).read(), {"__file__": p, "PATIENT": PATIENT})   # CT + emphysema map
# Slicer (Mac): PATIENT = "karl23"; p = r"<repo>/scripts/slicer_compare.py"; exec(open(p).read(), {"__file__": p, "PATIENT": PATIENT})   # CT + cavity + real collapsed + fit_final + pred
python scripts/add_wall_field.py --config configs/<p>.json [--grid 1.5] [--smoothing 3]   # wall field into an existing problem.npz
python scripts/init_output_dir.py --configs configs/*.json [--apply]   # new output_dir <- setup + v2 runs of the old one (dry run without --apply)
python scripts/check_jacobian.py --config configs/<p>.json [--set ...] [--solver getfem] [--options '{...}']
python scripts/compare_warp_getfem.py --config configs/<p>.json [--core torch] [--timing] [--fit] [--wall-only]
python scripts/wall_diagnose.py --config configs/<p>.json [--q 0.3] [--from-fit RUN] [--perturb r ...] [--set ...]
python scripts/collapse_sequence.py --config configs/<p>.json [--frames 30] [--mode fem|linear] [--set run_name=...]
python -m py_compile main_*.py eurelaps_lung/*.py eurelaps_lung/fem/*.py eurelaps_lung/fem/solvers/*.py scripts/*.py
python3 tests/test_wall_field.py; python3 tests/test_wall_potential.py; python3 tests/test_steps.py; python3 tests/test_calibration.py; python3 tests/test_predict.py; python3 tests/test_barrier.py; python3 tests/test_ct.py; python3 tests/test_trees.py   # Mac
```

Pass `2>&1 | tee <name>.txt` on the server so the user can paste the output. Many parallel jobs slow every solve (~15× with 28 jobs): use `JOBS` ≤ 4 when times or failures matter.

## Configs

- **One file per patient**, `configs/<p>.json` (16), made by `scripts/migrate_config.py` (removed 2026-11-19) from the old `<p>_wall_torch.json`: gravity supine → supine, E 1.36 kPa with ρ̄ 200 kg/m³ (1.7 kPa with ρ̄ 250 until 2026-11-17: same load), q0 fitted (start 0.3, 0.5 before), ν 0.30 (0.40 until 2026-11-17), wall = the inflated surface with 5 mm margin, smooth-field wall (`solver.wall_update: "potential"`, grid 1.5 mm, σ 3 mm), torch core, steps `check_inputs` → `fit`. `output_dir` = `FEM_v3_{HD,CZ}/<p>` (2026-12-02; `FEM_v2` before), with `hilum.lung: "inflated"` and `physics.barrier: {"phi": "ct", "onset": 0.03}` (user, 2026-12-02: the barrier is part of the calibration; onset 0.03, not the default 0.1, analysis/results.md 7g). Steps `ct` → `fit`. On the Mac (env `lungct`) the `ct` step runs with `--set data_dir=<repo>/Input_Data/<p> output_dir=<repo>/results/FEM_v3/<p> inputs.ct=<repo>/Input_CT/<file>`.
- **Patients:** left lung karl01, karl10, karl17, karl18, karl20, karl23, karl24, patient_1, patient_2, patient_3, patient_10; right lung karl02, karl04, karl06, karl08, karl19. karl = HD dataset, patient_* = CZ dataset. All 16 have fits (karl19 since the `as_triangles` fix). patient_2 is included again (user, 2026-11-17; it had been left out of the old wall runs).
- The old runs are reproduced with overrides: regions fit = `physics.gravity=null 'physics.perturbation={"regions":[1,4,8,14,25,40]}' fit.best_by=mean` (the existing `problem.npz` has those regions); free ap slope = `physics.gravity=null 'physics.perturbation={"gradient":["ap"]}'`; outer wall = `solver.wall_update=outer`.
- **Volume mesher: Netgen** (`fem_setup.mesh_size_mm` = its maxh 10, `mesh_optsteps3d` 10, `mesh_timeout_s`); Gmsh removed (user, 2026-11-18) after the server comparison (analysis/results.md 7d: same fits, rule and leave-one-out, E ~2 % higher; LGPL instead of GPL for Slicer). The old keys `mesher`, `gmsh_timeout_s`, `netgen_*` raise an error. `FEM_v3` setups are Netgen (made by the pipeline).
- Unknown keys raise an error; `_`-prefixed keys are comments; `data_dir` / `output_dir` relative to the JSON (or to `base_dir` for a config given as a dict), inputs to `data_dir`, outputs to `output_dir`.
- **Hilum:** `hilum.lung: "inflated"` in the cohort configs since 2026-12-02 (campaign v3), as the prediction defaults (no collapsed lung in a prediction); the `FEM_v2` calibration used `"collapsed"`; the difference is in analysis/results.md 7e (karl17, karl20 move a lot).
- A new import of an optional library (torch, warp, getfem, itk, scikit-learn, nvmath, pypardiso, pyacvd, netgen) goes inside the function that uses it: `tests/test_predict.py` checks that the prediction modules import without them.

## Code architecture

Steps (`eurelaps_lung/runner.py`, modules imported only when their step runs): `check_inputs` → `geometry` → `hilum` → `fem_setup` → `collapse` (forward, `main_predict.py`) / `fit` (inverse, `main_fit.py`). All surfaces are **LPS**. The first four get their config section; `collapse` and `fit` get the whole `PipelineConfig`.

| File | Role |
|---|---|
| `eurelaps_lung/config.py` | schema and loader: `Param` (number = fixed, `{fit, init, bounds}` = fitted), `PhysicsConfig`, `PipelineConfig.solver_options()` (solver options + wall stiffness / material from physics) |
| `eurelaps_lung/runner.py` | `STEPS`, logging (`output_dir/logs/{fit,predict}.log`, `config_used_<name>.json` = the config with the overrides), `run_steps`: shared by the entry points |
| `eurelaps_lung/predict.py` | prediction: `run(config file or dict, collapse=% / "target" / None, params, from_fit, frames, ...)` → summary, `default_config()`, CLI (`main_predict.py`, `python -m eurelaps_lung.predict`, the Slicer extension) |
| `eurelaps_lung/data/predict_default.json` | the prediction defaults (calibrated model, with the compression barrier onset 0.03: a prediction needs `physics.emphysema` and the CT or its values, `predict.ct_missing` refuses before the geometry; torch on CPU + SuperLU). `configs/templates/new_patient.json` must keep the same model sections (`tests/test_predict.py`) |
| `pyproject.toml` | package `eurelaps-lung`; default deps = prediction minus vtk / torch (Slicer has them); extras `vtk`, `torch`, `fit`, `gpu`, `warp`, `standalone`, `server`. `requirements.txt` = `-e .[server]`. Version also in `eurelaps_lung/__init__.py` |
| `eurelaps_lung/calibration.py` | rules `E` / `E_rho` / `sg_rho` (`fit_rule`, `apply_rule`, `rule_overrides`), `fit_overrides` (parameters made free for the cohort fits, `FIT_PARAMS` bounds: E 160–16000 Pa at ρ̄ 200 = the 200–20000 of the fits at 250, scaled to the config's density), `in_bounds` (E compared at ρ̄ 200, `E_at`), rule file; numpy only |
| `eurelaps_lung/check_inputs.py`, `raster.py` | input checks (need the collapsed lung) |
| `eurelaps_lung/vtk_mesh.py` | `Surface` (numpy points + triangles or lines, point / cell / field data; `to_vtk` / `from_vtk`) and the VTK filters, readers, writers the steps use, set as the pyvista methods they replace (2026-11-18). No pyvista in the package except pyacvd in `surface_mesh.py` (Slicer has VTK, not pyvista) |
| `eurelaps_lung/data_io.py` | surface I/O with the coordinate space (`read_surface` → `Surface`, `write_surface`), markups, images (itk imported only there) |
| `eurelaps_lung/surface_mesh.py` | `geometry` step: ACVD remesh of the inflated and the collapsed lung, same settings; pyacvd gets a pyvista wrap of the surface |
| `eurelaps_lung/hilum.py` | hilum rings and spheres |
| `eurelaps_lung/fem/setup.py` | `fem_setup`: clamp, wall (surface + smooth field), optional Ward regions, Netgen → `problem.npz`. FEM-library-free |
| `eurelaps_lung/fem/problem.py` | `CollapseProblem` (arrays of `problem.npz`; old files load: `has_target`, `has_wall`, `has_wall_field`) |
| `eurelaps_lung/fem/load.py` | `LoadModel` (builds the levels from `PhysicsConfig`) and `Level` (x → q per triangle, body magnitude, ν; `chain` = Jacobian chain rule; `x0_from` = warm start; `describe` → physical units) |
| `eurelaps_lung/fem/fit.py` | `Loss` (plane + symmetric), `run_level` (lsq with analytic Jacobian, anchoring), `run`; also `make_solver`, `sign_check` |
| `eurelaps_lung/fem/forward.py` | forward run, `find_q0` (volume-ratio search) |
| `eurelaps_lung/fem/results.py` | `write_run`: `surface.vtp`, `state.npz`, `summary.json`; `target_errors` |
| `eurelaps_lung/fem/sequence.py` | collapse sequence + the Slicer loader script (tumour frames, centroid and path when there is a tumour) |
| `eurelaps_lung/fem/structures.py` | the structures inside the parenchyma (`config.STRUCTURES`: the tumour), each with its input surface and its material (`physics.materials`): `load` (before solving), `write_state` (run), `write_frames` (sequence). forward / results / sequence call only these |
| `eurelaps_lung/fem/trees.py` | model accurate: `TreeGrid` (trees and lung voxelised with VTK, radius from the distance transform, medial points), `local_h` (Netgen size limits), `tet_labels` (tree of each tet by centroid); numpy + scipy + VTK |
| `eurelaps_lung/fem/tumour.py` | `TumourTracker` (a structure tied to the mesh by barycentric coordinates; `measure(U)` → deformed surface, centroid, depth, closest pleura point), its outputs (`write_state`, `write_frames`), numpy closest point / inside tests; numpy + scipy only |
| `eurelaps_lung/fem/run_control.py` | `Tracker` (history, best state, checkpoints, stops), watchdog |
| `eurelaps_lung/fem/wall_field.py` | `signed_distance_grid` (VTK), `WallField` (numpy tricubic B-spline: value, gradient, Hessian), `penalty` |
| `eurelaps_lung/fem/geometry.py` | surface helpers, `WallDistance` (closest point + interpolated normal; VTK) |
| `eurelaps_lung/fem/regions.py`, `anchor.py`, `volume_mesh.py` | Ward regions, clamp, Netgen (subprocess) |

FEM cores (`eurelaps_lung/fem/solvers/`):

| File | Role |
|---|---|
| `base.py` | `ForwardSolver`: `set_regions`, `set_body(direction)`, `solve(q, nu, body=0)` → surface displacement, `jacobian(q, nu, with_nu, with_body)`, `get_state` / `set_state(state, load, body)`, `export_volume`; `supports_wall`, `supports_body` |
| `__init__.py` | registry `getfem`, `warp`, `torch` (lazy import) or `"module:Class"`; `options_for` |
| `common.py` | `DEFAULTS` solver options, `mat_params`, `adaptive_path`, `wall_gap_change` |
| `nodal.py` | `NodalSolver`: everything except assembly for the P1 cores: mesh prep, sparsity, `_csr(Kb, Fb)`, `LinearSolver`, GetFEM-replica Newton, load path on the vector [face pressures, body magnitude], wall `potential` (field force + exact tangent in `_assemble_at`) or `outer` (rounds, linearisation cache), body force, Jacobian |
| `torch_solver.py` | `TorchFEM` (assembly only, differentiable, any device / dtype: physics loss for the GNN) + `TorchSolver` (cpu / cuda float64). Stress and tangent by `torch.func` |
| `warp_solver.py` | Warp kernels: hand-derived `nh_P` / `nh_dP`, pressure, linearised wall |
| `getfem_solver.py` | GetFEM core (MUMPS), validation only: `outer` wall, no smooth-field wall, no body force, no other material |
| `materials.py` | torch materials as energy W(F, nu, **params) with E = 1: `neo_hookean`, `mooney_rivlin` (unvalidated). New material = new function + entry in `MATERIALS` |

- Block layout for `_csr`: `Kb[t, a, b, i, j] = dR[node a, i] / dU[node b, j]` (n_tets, 4, 4, 3, 3); `Fb` the same per face (n_faces, 3, 3, 3, 3).
- New features go in `nodal.py` when they can (torch and Warp both get them). A new material is torch only unless asked; Warp needs new `nh_P` / `nh_dP` and `_dfint_dnu`.

## Implementation notes

Not obvious from the code; the reasons and numbers are in analysis/results.md.

- **`ct` step** (`eurelaps_lung/ct.py`, 2026-11-19): from `inputs.ct` (+ `inputs.contralateral`) → `output_dir/ct/ct_values.json`; `load_config` fills `physics.ct_density` / `ct_emphysema` from it when the config does not set them (the cohort configs no longer set them); `physics.emphysema` (yes / no) is the user's. The inputs decide the mode: with `inputs.collapsed` = pneumothorax CT (density = collapsed-lung mass / cavity, emphysema on the contralateral lung), without = CT of the inflated lung; an inflated-mode LAA% > 40 (`ct.INFLATED_LAA_WARN`) warns that it is likely a pneumothorax CT without the collapsed lung (karl04: 65 %, φ 0.435 instead of 0.12). The cohort CTs are all pneumothorax CTs. A barrier `{"phi": "ct"}` without the values yet is `pending` (resolved by the `ct` step in the same process, `config.resolve_barrier`; `solver_options` refuses a pending one). The numpy functions of `ct.py` (density, emphysema, `inflated_lung`, `barrier_phi`) are what the Slicer extension calls on its arrays; `scripts/ct_density.py` uses them for the cohort table.
- **Compression barrier** (`physics.barrier`, 2026-11-19, METHODOLOGY.md 3.4.1): `nodal.barrier_terms` (closed-form force and tangent, J only) added in `_assemble_at` after the core's assembly, so torch, Warp and the numpy test core all get it, with any material; solver option `barrier` = {phi, stiffness, onset} (GetFEM refuses it: `config.solver_options` raises). J ≤ φ in a trial = rejected like an inverted tet. φ = "ct" needs `physics.ct_density` and `physics.emphysema` (yes / no, the user's visual reading: the index does not separate mild cases), plus `physics.ct_emphysema` (LAA%) when yes; the configs set `emphysema`, the CT values come from `ct/ct_values.json`. Since 0.3.0 (user, 2026-12-02/03) the barrier (onset 0.03) is part of the calibration and mandatory in a prediction (`predict.ct_overrides(barrier=False)` raises; research runs can still `--set physics.barrier=null`, with a warning). `barrier_report` → summary `compression`; `volume.vtk` has the cell field `VolumeRatio` (J).
- **Load parametrisation:** the gravity term is `s_g · hn`, `hn = (h − h̄) / L` per triangle (`h` = −e_A · centroid, `L` its extent over the free triangles), `s_g = ρ̄ g L / E`. The fitted parameter is `gravity_slope` = s_g (same scale as q0), reported as E; the E bounds become slope bounds. The body force direction passed to the solver is `(e_B − e_A) / L`, its magnitude `s_g`, so one number scales both.
- **`physics.gravity.turn`** (2026-12-02, Domenico Riggio, METHODOLOGY.md 3.3): `config._physics` stores `gravity["gradient"]`, the direction whose pleural gradient is released, and `LoadModel` uses it as e_A. `"inflated"` (default) = e_B: turned with the lung inflated, then collapsed (operating room), no body force; `"collapsing"` = the CT's e_A + body force (the model before). Supine → supine (cohort, calibration, rule) is the same load in both, bit for bit (`tests/test_steps.py::test_turn`; on the Slicer patient of 2026-12-02 supine 7e-14 mm from the old run, `collapsing` lateral 5e-14 mm). **The user's rule: supine must never change.**
- **Tumour** (`inputs.tumour`, Domenico Riggio 2026-12-02, in 0.4.0, METHODOLOGY.md 5.1): the tumour's segment exported as a closed surface (the user and Domenico, 2026-12-03: only this input). Material `physics.materials.tumour` = `"parenchyma"`: passive, the solution is unchanged (`tests/test_steps.py::test_tumour_in_run`: same collapse with and without it). Through `fem/structures.py`: `forward.run` calls `structures.load` before solving (an outside centroid fails early); `results.write_run` → `structures.write_state` → `tumour.vtp`, `tumour_reference.vtp`, summary `tumour` (+ `source`, `material`); `make_sequence` → `structures.write_frames` → `tumour_###.vtp`, `tumour_path.vtp`, `tumour_track.csv` (columns `tumour.TRACK_COLUMNS`, LPS mm), from each frame's nodal state (`solver_state` = nodal U; frames without one: the run's U × load fraction). Needs a core whose state is the nodal displacement (torch, Warp, numpy; GetFEM: not tracked, warning). The tumour surface must be consistently oriented (volume centroid). `main_predict.py --tumour FILE`, `predict.run(..., tumour=)`. The Slicer extension passes it on its branch `exp/live-surgery-simulation` (a "Tumour" input), to be merged with the package 0.4.0.
- **Materials** (`physics.materials`, 0.4.0, the user 2026-12-03): `{"parenchyma": {name, nu, params}, "<structure>": "parenchyma"}`; `physics.material` is refused with the new name. `config._materials` fills `PhysicsConfig.material` / `material_params` / `nu` (the parenchyma: the cores and the fit see the same fields as before) and `materials` (structure → material). A structure with a material of its own is refused until the mesh has its elements (Netgen subdomain or tets inside it) and the cores a material per element (torch: one vmap per material, E ratio and ν per element; Warp, the barrier φ, the ν column of the Jacobian, the body force density): then `structures.py` is where a run learns which elements are which.
- **Model accurate** (`model`, `inputs.trees`, `fem_setup.trees`, `physics.materials.<tree>`; Domenico Riggio's branch, 2026-12-08, METHODOLOGY.md 3.4.2, results 5n): `fem_setup` writes `fem/setup_accurate/` (the fast setup untouched): `trees.TreeGrid` → `volume_mesh.tet_mesh(local_h=...)` (Netgen `CalcLocalH` + `RestrictLocalH` in the subprocess; `MeshingParameters.RestrictH` alone does nothing on a given surface mesh) → `problem.tet_label` (0 parenchyma, k = `config.TREES[k-1]`). `config.solver_options` gives the core `tree_materials` = {label: material, params, E_ratio = E_tree / E, nu}; refused with E fitted and on cores other than torch. `TorchFEM(groups=...)`: one vmap per group, stress and tangent × E_ratio, the group's nu (None = the solve's nu, so `_dfint_dnu` sees only the parenchyma). The barrier acts on the parenchyma tets only (`NodalSolver.barrier_tets`). Without trees one group: identical to before (karl01 fast reproduces the v2 fit, ASSD 5.505 mm). Speed: the cost is SuperLU's factorisation, so accurate sets `linear_ordering: "symmetric"` and `newton_reuse` 0.8 (`config.ACCURATE_NEWTON_REUSE`, modified Newton in `nodal._newton`, `LinearSolver.factorize`); both default off, `fast` bit-identical. Summary keys `model`, `trees`. `predict.run(model=, trees=, tree_materials=)`, `--model`, `--trees`; `predict.TREE_MATERIALS` placeholders.
- **Core regions:** one per free triangle when the load varies in space (gravity or slopes), else the Ward regions, else one. `Level` checks that the core regions resolve the field. GetFEM builds one brick per region: slow with gravity.
- **Regions perturbation replaces q0:** the region values carry the mean; their start is the projection of the starting field. `describe` then reports q0 as the area-weighted mean.
- **State files** (`state.npz`, `best_state.npz`): `q` and `tri_labels` as the core sees them (unsigned q; `pressure_sign` stored), `body`, `body_direction`, `nu`, `params`, `solver_state`: enough to re-solve (sequence, `wall_diagnose --from-fit`).
- `fit.run_level` re-anchors the solver to the lowest-cost state of the level before each solve (`set_state(state, load, body)`), and stops the level if its first solve fails. Cores without the body force are called with the two-argument forms.
- **Wall `potential`:** `problem.npz` holds `wall_grid` / `wall_origin` / `wall_spacing` / `wall_smoothing_mm` / `wall_field_allow`. A Newton trial with a surface point outside the grid is rejected like an inverted element (`fail_inverted`). The cores' own (linearised) wall term is skipped (`_assemble(..., wall=False)`). The margin is measured with the smoothed field, so against the exact wall the points go ~2.5 mm beyond it (summary: `wall_max_penetration_mm` exact, `wall_field_max_penetration_mm` smoothed).
- **Wall `outer`:** unsettled after `wall_max_updates` = failure; a settled state keeps the linearisation it was solved with (Jacobian too, Gauss-Newton); states loaded from a file have none and re-linearise.
- `Loss`: the forward plane term is only Gauss-Newton on a triangulated target (interpolated vertex normal ≠ distance gradient); the symmetric term's gradient is exact.
- **E rule** (`physics.E_Pa {"rule": "collapse"}`): resolved in `config._physics` into a fixed E from `collapse.volume_ratio`, recorded as `physics.E_rule`; `describe` reports it. The coefficients come from a **rule file**, not code (since 0.1.1): `eurelaps_lung/data/rules.json` (since 0.3.0: 3.5183, −0.013229 = `calibration/E_v3_on003.json`, the `fitE_on003` fits of campaign v3 with the inflated hilum and the barrier, 2026-12-03; before 3.5380, −0.012883 from `fitE_netgen`, and 3.5332, −0.013455 on gmsh), or `$EURELAPS_RULES`; `config.E_RULE_A/B/INFO` are that file's values at import. With `collapse.p0_Pa` / `q0` in a config the rule cannot apply (no collapse %): a clear error asks for E; `predict.run(p0=..)` / `--p0` without E use `predict.PRESSURE_E_PA` = 1200 Pa (user, 2026-12-03, results 7i; the extension sets the same E when driven by the pressure). The rule file also has the **q0 rule** (log₁₀ q0 = a + b × collapse %, `calibration.fit_q0_rule`, same patients), used only by `calibration.estimate` / `predict.estimate` (the p0 of a collapse %, the collapse % of a p0 and E) and recorded in `summary["prediction"]`. `physics.ct_density` is report only (`E_Pa_ct`, `p0_Pa_ct` in the summary).
- `forward.find_q0`: first guess `(1 − ratio) · K/E`, extrapolation at most ×2 until bracketed (slope of the last two solves when there are two, else the secant from the origin, which near the compression limit gave ever smaller steps: patient_2 stopped at 0.144 for 0.137 in 15 solves, 2026-12-02), then secant kept 10 % away from the bracket ends; a failed solve halves the step from the last good q0, but a solve out of `max_solve_s` (counter `fail_time`) stops the run at once, also in `sign_check` (`fit.timeout_error`: on the server CPU, 2026-12-03, 13 halvings × 600 s were wasted).
- Summary keys (`runs/<run>/summary.json`): `physics` (E_Pa, q0, p0_Pa, nu, gravity {positions, turn, gradient, extent_mm, slope_pE, gamma_pE_per_mm, body_force}, fitted), `volume_ratio`, `collapse_percent`, `assd_mm`, `mean_err_mm`, `mean_normal_err_mm`, `target_to_fitted_mm`, `target_volume_ratio`, `rigid_rotation_deg`, wall penetrations, `solver_stats`, `tumour` (with inputs.tumour: reference centroid / volume, points outside the lung, `inflated` {depth_mm, edge_to_pleura_mm, closest_pleura_mm, volume_mL}, `collapsed` {centroid_mm, displacement_mm, depth_mm, closest_pleura_mm, edge_to_pleura_mm, volume_mL, volume_change_percent}, and with a sequence `path_length_mm` (distance travelled by the centroid), `frames`: written by `structures.write_frames` into the summary); fit: `stop_reason`, `levels`, `evals`, `failed_solves`, `parameters`; forward: `solves`, `volume_search`.

## Validation status

- Torch / Warp vs GetFEM (karl04, before the rewrite): no wall rel ~1e-15, `outer` wall ≤ 1e-11; Jacobian vs FD ~1e-8. Not rerun after the rewrite (the cores' assembly did not change; `nodal.py` did: load vector with the body magnitude, options removed).
- Smooth-field wall on the server (torch, 4 patients, 2026-11-16): Jacobian vs FD 9e-7; E 1.7 and 1 kPa fits from rest with no failed solve (analysis/results.md 7b).
- On the Mac (numpy core, karl04): wall tangent vs FD 1e-7, Jacobian with contact 3e-8, body-force column 1e-7; the rewritten `fit` reproduces the server result of the previous code (ASSD 9.00 mm, p0 1283 vs 1282 Pa, 11 solves); a fit of (q0, E) on a synthetic target recovers them; forward to a volume ratio in 3 solves.
- After the rewrite, on the server (torch, karl04, 2026-11-16): the new `fit` reproduces the previous code evaluation by evaluation (ASSD 9.001 mm, 11 solves); `check_jacobian.py` core 2.6e-8, load model 2.2e-9; `add_wall_field.py` on 12 setups.
- **Not yet run on the server after the rewrite:** the `collapse` step, a body-force run, the regions / gradient perturbations, `geometry` / `fem_setup` (their output must equal the existing files), `fit_cohort.py`, `summarize_runs.py`, `compare_warp_getfem.py`, `wall_diagnose.py`, `collapse_sequence.py`, the three entry points `main_fit.py` / `main_calibrate.py` / `main_predict.py` (2026-11-17; on the Mac: tests and the rule of the `fitE_nu30` fits). Not validated against GetFEM: the smooth-field wall and the body force (GetFEM has neither), `mooney_rivlin`.

## Open technical points

Open tasks and decisions are in NEXT.md, open problems in analysis/results.md section 9. Code-level ones only:

- Decided (user, 2026-11-17): `newton_maxit` 50 in the configs (30 was reached inside some solves with the `potential` wall), wall smoothing σ 3 mm kept (points leave the true wall by ~2.5 mm beyond the margin).
- `level_min_improve` 0.005 may stop levels early (0.001–0.002 suggested). Seen 2026-11-17 on the synthetic test (`test_fit_recovers_parameters`, numpy core): truth E 1200 / start 2500 at density 200 stops on "level plateau" at ASSD 0.48 mm (E 1167, q0 0.344), while the same slopes at density 250 converge to 0.0006 mm; the test now uses E 960 / start 2000.
- `summarize_runs.py` is the table of the runs (no pressure-pattern analysis, no plots; the old layout's `summarize_fits.py` is in git history).
- Possible speed-ups: torch assembly (`torch.compile`, closed-form Neo-Hookean tangent).
