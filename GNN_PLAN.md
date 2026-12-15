# GNN surrogate of the lung-collapse FEM: implementation plan

Plan for a **separate repository** (`Lung_GNN`, package `eurelaps_gnn`, distribution `eurelaps-gnn`; implementation started 2026-12-11: its NEXT.md has the status, its CLAUDE.md the implementation notes) that trains a graph neural network to reproduce the forward FEM model of this repository (`eurelaps_lung` ≥ 0.5.0, the first with `fem/torch_physics.py`) and then uses it on the real patients. Decisions taken with the user on 2026-12-09/11 (NEXT.md, "Towards the GNN"); the open points are marked **[decide]**.

Contents:
1. Goal and principle
2. What the FEM gives (exact API of `eurelaps_lung`)
3. Data: public lungs for training, the 16 patients for testing
4. Sample generation: forward solves only, online, cached on disk
5. Graph and features (network input / output); 5b. Dataset and DataLoader (online training)
6. The network: PhysicsNeMo MeshGraphNet (+ a plain torch reference for deployment)
7. Losses: data, physics, physics only; architecture comparison (neural operators)
8. Torch versions of the wall and the barrier (needed by the physics loss)
9. Training
10. User-facing inference: collapse % or pressure → collapsed lung
11. Trainable physical parameters against the real collapsed lungs
12. Evaluation
13. What to take from MONAI, MONAI Physio, PhysicsNeMo, PyG
14. Two repositories (dependency, not fork), environment and dependencies
15. Code architecture: layers, data types, registries (models, losses, metrics), features, entry points, folders; 15b. Configs (JSON)
16. Milestones with acceptance tests
17. Risks and known limits

---

## 1. Goal and principle

**Goal.** Given an inflated lung (geometry, hilum, cavity wall, CT-derived compression limit) and a load (collapse % or pressure, patient position), predict the collapsed lung (the nodal displacement field) in milliseconds instead of the FEM's seconds to minutes, so that it can run interactively (3D Slicer) and be differentiated (fast inverse problem, end-to-end calibration).

**Principle: the network sees what the FEM sees.** The FEM solution depends only on

- the geometry (reference mesh, clamped hilum, cavity wall),
- the dimensionless load: `q = q0 + s_g · hn` per surface triangle and the body force, with `q0 = p0 / E` and `s_g = ρ̄ g L / E`,
- ν and the compression limit φ (onset fixed at 0.03).

E and p0 do not enter separately (the Neo-Hookean energy scales with E; the code runs with E = 1). So the network takes `(q0, s_g, gravity directions, turn, ν, φ)`, not the collapse % or the pressure: the conversion from what the user gives (collapse % or pressure, position) happens outside the network (section 10). Two consequences:

- every frame of a load ramp is a valid training sample (frame k = the same load scaled by k/N);
- one network serves both the pressure-driven and the collapse-%-driven predictions.

**Gravity behaves exactly as in the FEM** (user's requirement): changing the patient's position changes the load the same way `eurelaps_lung.fem.load.LoadModel` does (section 5.3).

---

## 2. What the FEM gives (exact API of `eurelaps_lung`)

Install this repository in the GNN environment (`pip install -e <path>/lung_collapse[torch]`, or the server extras). Everything below is LPS, millimetres, stresses relative to E (E = 1 inside the cores).

### 2.1 Per lung, after the pipeline steps `ct` → `geometry` → `hilum` → `fem_setup`

| File (in `output_dir`) | Content |
|---|---|
| `fem/setup/problem.npz` → `eurelaps_lung.fem.problem.CollapseProblem.load(path)` | `nodes (n,3)` reference volume nodes; `tets (m,4)` positive P1 tets; `surface_nodes (N,)` volume index of each surface point; `tris (T,3)` surface triangles (surface-point indices, outward); `clamped_tri (T,)` hilum triangles (u = 0); `wall_grid`, `wall_origin`, `wall_spacing`, `wall_smoothing_mm`, `wall_field_allow (N,)` the smooth cavity wall; properties `reference` (= surface points), `faces` (triangles as volume node indices), `clamped_points`, `wall_field()` → `WallField` |
| `fem/setup/setup_summary.json` | `anchor_center_lps` (hilum centre; `eurelaps_lung.fem.fit.hilum_position(cfg)` reads it) |
| `ct/ct_values.json` | CT density, emphysema volume (LAA%), filled into `physics.ct_density` / `ct_emphysema` by `load_config`; φ = `eurelaps_lung.ct.barrier_phi(ct_density, emphysema, ct_emphysema)` |

The exact paths come from the config (`cfg.setup_dir`); use the config object, not hard-coded paths.

### 2.2 The load

`eurelaps_lung.fem.load.LoadModel(cfg.physics, problem, hilum_position(cfg))`:

- `model.hn (T,)`: normalised height of each triangle centroid against the released gravity direction e_A, `hn = (h − h̄)/L`, `h = −e_A · centroid`, zero on clamped triangles;
- `model.extent` = L (mm), `model.slope_of_E(E)` = `s_g = ρ̄ g L / E` (ρ̄ = `physics.tissue_density` = 200 kg/m³, `RHO_G` = 9.81e-3 Pa/mm per kg/m³);
- `model.body_direction (3,)` = `(e_B − e_A) / L` (zero unless `turn = "collapsing"` with different positions), `model.has_body`;
- `level = model.forward_level()`: `level.q_tri(x)` = q per triangle (NaN on clamped), `level.q_solver(x)` = what the core gets, `level.body(x)` = body-force magnitude (= s_g when there is a body force), with `x = [q0]`.

### 2.3 The solver

```python
from eurelaps_lung.config import load_config
from eurelaps_lung.fem.problem import CollapseProblem
from eurelaps_lung.fem.load import LoadModel
from eurelaps_lung.fem.fit import make_solver, sign_check, hilum_position

cfg = load_config(config_dict, overrides, base_dir=...)       # predict.default_config() filled in
problem = CollapseProblem.load(cfg.setup_dir / "problem.npz")
model = LoadModel(cfg.physics, problem, hilum_position(cfg))
level = model.forward_level()
solver = make_solver(cfg, problem, model)                     # torch core, wall "potential", barrier from physics
sign = sign_check(solver, problem, cfg.fit.sign_check_q, cfg.physics.nu.value)
solver.set_regions(level.labels, level.n_solver)
Us = solver.solve(sign * level.q_solver(x) * lam, nu, level.body(x) * lam)   # None if it failed
U = solver.get_state().reshape(-1, 3)                         # nodal displacement, all volume nodes
```

- `solve` returns the **surface** displacement, `get_state()` the **nodal** one (flat, `3n`). Store the nodal one.
- Each `solve` is warm-started from the previous converged state (internal load path, `adaptive_path`); `solver.reset()` goes back to rest. A failure returns `None` (inverted element, J ≤ φ, out of the wall grid, Newton not converged); `solver.stats()` has the counters (`fail_time` = out of `max_solve_s`).
- With a body force, call `solve(q, nu, body)`; without, `solve(q, nu)` is equivalent (body 0).
- `eurelaps_lung.fem.sequence.make_sequence` and `forward.find_q0` show the same calls in context.

### 2.4 Physics pieces for the losses

- `eurelaps_lung.fem.solvers.torch_solver.TorchFEM(nodes, tets, faces, material="neo_hookean")`: differentiable `residual(U, fq, nu) = internal_forces(U, nu) + pressure_forces(U, fq)`, `(n, 3)`, any device / dtype; `fq` = pressure per face **with the sign** (`pressure_sign` of `state.npz` × the `sign_check` sign: `CollapseResidual` handles it: section 8).
- The full residual (material + pressure + barrier + body force + wall): `eurelaps_lung.fem.torch_physics.CollapseResidual` (section 8, done). `TorchFEM` alone lacks the wall, the barrier and the body force: use `CollapseResidual`.

### 2.5 Rules (user-facing conversion)

`eurelaps_lung/data/rules.json` (read by `eurelaps_lung.predict.rules()`, `eurelaps_lung.calibration.load_rules()`): the **E rule** `log10 E = a + b · collapse%` (a 3.5183, b −0.013229, ρ̄ 200, ν 0.30, collapse 23–86 %) and the **q0 rule** (`log10 q0 = a + b · collapse%`). `predict.estimate(collapse=..., p0=..., E=...)` returns the matching (E, q0, p0, collapse %). `predict.PRESSURE_E_PA` = 1200 Pa is the E of pressure-driven predictions.

---

## 3. Data

### 3.1 Training lungs: public CT datasets

The user has public datasets with **CT + lung + lobes + vessels (+ airways)**. **[decide]** which datasets (names, licences, formats). Per CT, two lungs (left and right), each a separate FEM case but **not an independent sample**: the two lungs of one CT share the patient, the scanner and the reconstruction. Every prepared lung records `dataset`, `patient_id` (the CT it comes from) and, when the DICOM / NIfTI header has them, `scanner` (manufacturer, model), slice thickness and kernel (`prepare_report.json`, `LungStatic`): the splits and the reports group by them (sections 9, 12.3).

Per lung, run the existing pipeline once (offline, it is slow and can fail):

1. Export the segmentations as surfaces (LPS, VTK / VTP; `eurelaps_lung.data_io.write_surface`): `lung_inflated` (one lung), `airways`, `arteries`, `veins`. MONAI or SimpleITK for the image side (section 13); marching cubes + smoothing as for the cohort.
2. A config from `eurelaps_lung.predict.default_config()` with `patient`, `data_dir`, `output_dir`, `inputs` (inflated, structures, ct), `physics.emphysema` (yes / no).
3. `eurelaps_lung.runner.run_steps(cfg, ["ct", "geometry", "hilum", "fem_setup"])` (or `main_predict.py ... --steps ...`).
4. Quality checks, kept in a per-lung `prepare_report.json`: Netgen succeeded, node count (~1000–2000 at `mesh_size_mm` 10), clamp found (number of clamped triangles), wall field built, `ct` values plausible (density, LAA%, and the inflated-mode warning `ct.INFLATED_LAA_WARN`), one sign check solve and one moderate solve converge.

Points to settle:

- **Hilum.** The three trees are segmented in these datasets: the clamp is built as now (`fem_setup.clamp.points = ["hilum", "airways", "arteries", "veins"]`). No model change.
- **Emphysema yes / no [decide].** In the cohort it is the user's visual reading. For hundreds of lungs: an automatic rule, e.g. `emphysema = LAA%-950 > threshold`, chosen after looking at the LAA% distribution of the public CTs. φ = `ct.barrier_phi(...)`.
- **`ct` step in inflated mode** has never run on a real preoperative CT (NEXT.md): the first public cases are its test (density in a plausible range, φ ~0.1–0.2).
- **Lobes:** stored but not used (the FEM is one body, METHODOLOGY.md assumption 7). Keep the label per tet (majority vote of its centroid in the lobe labelmap) in the per-lung files for later.
- **Domain gap:** the cohort's "inflated lung" is the pneumothorax cavity of the CT, the public ones are real inflated lungs. Report the gap (volume, shape statistics) and test on both.
- **Mesh [decide].** Two candidates. (a) The prediction defaults and campaign v3: Netgen `maxh` 10 mm, ~1200 nodes / 3000–7000 tets per lung; not converged (analysis/results.md: 1–2 mm mean against a fine mesh), but what the rules `rules.json` were calibrated on. (b) Campaign v4 (2026-12-10): `maxh` 3.5 mm, 66 000–266 000 tets: 20–50× larger graphs and slower solves (fewer samples, more GPU memory, the plain MGN reach problem worse). Recommended: (a) for the first round, (b) later as the resolution study of the neural operators (7.4). The training lungs and the test patients must use the same setting.

### 3.2 Test lungs: the 16 cohort patients

`/home/jovyan/Dataset_Lungs/{HD_dataset/FEM_v3_HD, CZ_dataset/FEM_v3_CZ}/<p>/` (Netgen setups at 10 mm, hilum on the inflated lung, barrier onset 0.03; or `FEM_v4_*` at 3.5 mm with `fitE_v4` / `loo_v4`, according to the mesh decision of 3.1). Each has a real collapsed lung (`problem.target_points / target_tris`), the fits `fitE_on003` (q0, E per patient) and the leave-one-out runs `loo_on003`. **Never train on them** (not even their loads: the test is per patient).

**What the cohort has already been used for.** The E and q0 rules (`rules.json`, `calibration/E_v3_on003.json`) were fitted on these 16 patients. So:

- *Surrogate vs FEM* (12.1) is independent of the rules: the FEM and the GNN get the same load, whatever it is.
- *Pipeline vs reality in prediction* (12.2) is not, if the rules of all 16 are used to predict each of them. There the rules are the **leave-one-out** ones: for patient p, `calibration.fit_rule` on the other 15 (as `main_calibrate.py` phase 3 does for the FEM, run `loo_on003`), and q0 from the patient's collapse % by a search with the GNN (the analogue of `find_q0`, section 10), not from the q0 rule. The FEM numbers to compare with are `loo_on003`, made the same way.
- The **generator's sampling** must not depend on the cohort either (section 4.3): wide fixed ranges, not the rules; the cohort's fitted (q0, s_g) are only used afterwards, to check that the training covers them.
- A truly external test (another pneumothorax dataset with a collapsed lung, or new patients of the two centres) remains the only fully independent one; when there is one, it is reported apart.

### 3.3 Augmentations that need no new solve

The FEM is isotropic and homogeneous, so these transforms of a solved sample are exact solutions of the transformed problem:

- **Mirror left ↔ right** (x → −x in LPS): mirror the nodes, the displacement, the wall-field features and the gravity vectors (their x component); flip the tet and triangle orientation (swap two indices) so that volumes stay positive. **Mathematically** exact: the mirrored sample is the solution of the mirrored problem (isotropic, homogeneous material). **Anatomically** it is a hypothesis, not a fact (user, 2026-12-11): a mirrored left lung is not a right lung (two lobes instead of three, the cardiac notch and the concave mediastinal face of the heart, the hilum at another height and position, the vessels and airways of the other side, a different clamp). It may teach the network geometries that never occur. So the mirror is **off by default** and an **ablation** (`data.augment.mirror`, section 12.3): kept only if it improves the error on lungs never seen (validation patients, then the cohort), measured per side. A direct test of the hypothesis: train on the left lungs only, with and without their mirrors, and test on right lungs (and the reverse). Mirrored lungs stay in the split of their source patient.
- **Rigid rotation** of everything (geometry, U, gravity vectors, wall gradients): exact, but anatomically the LPS frame is meaningful (gravity is given in it). Use small rotations only (±10°), as a robustness augmentation, or none.

---

## 4. Sample generation: forward solves only, online, cached on disk

No fits: the calibrated forward model of `eurelaps_lung` (the same as `predict.run` and the Slicer extension), driven by sampled loads.

### 4.1 Architecture

```
prepare (once per lung, offline)   ->  lungs/<lung_id>/{lung.json, ct/, fem/setup/problem.npz, static.npz, prepare_report.json}
                                       the list of lungs is static: the training config names their folders
main_train.py (data.source "online")
  ├─ generator workers (processes)  ->  cache/<generation>/runs/<lung_id>/<seed>.npz   (random config -> FEM -> frames)
  └─ DataLoader                     <-  reads the cache; never waits for a solve (section 5b)
```

The user's idea (2026-12-11): the training is given the folders of the prepared lungs, and it makes the collapses itself, online, with random parameters; what has been solved is kept in a cache, so it is never solved twice and a later run (or a restart) starts from what is there.

- **Why a cache and not solves inside `__getitem__`:** a solve takes ~2–60 s on the server (analysis/results.md), some fail; the GNN consumes hundreds of samples per second. Solving inside the DataLoader would leave the GPU idle and redo the same solves each epoch. The generator workers run beside the training and fill the cache; the DataLoader samples from what is in it, with a preference for the new runs (section 5b).
- **Same code standalone:** `main_generate.py` runs the same workers without training (to pre-fill the cache, or on another GPU / machine writing to the same folder). The cache does not care who wrote a run.
- **Size:** a sample is `U` (n × 3 float32, ~1200 nodes → ~15 KB) plus ~20 numbers; the mesh is stored once per lung. 100 000 samples ≈ 1.5 GB.
- **Determinism:** each run has a seed `(lung_id, run_index)`; its parameters are a pure function of the seed, so the cache can be regenerated or extended reproducibly.
- **Workers:** one process per worker, each with its own solver per lung; JOBS ≤ 4 on the server (many parallel jobs slow every solve, ~15× with 28). The GPU torch core is fast (sign check 2 s on the GPU vs 10 min on the server CPU, results 1b): if the generator and the training share a GPU, give the generator its own (or check the contention).

### 4.2 One generator run

```python
def generate_run(lung, seed, frames=10):
    rng = np.random.default_rng(seed)
    p = sample_parameters(rng, lung)               # section 4.3: E (or s_g), q0, positions, turn, nu
    overrides = [
        "physics.gravity=" + json.dumps(dict(reference=p.e_ref, collapse=p.e_col, turn=p.turn)),
        "physics.E_Pa=%r" % p.E,
        'physics.collapse={"q0": %r}' % p.q0,
        "physics.materials.parenchyma.nu=%r" % p.nu,
    ]
    cfg = load_config(lung.config, overrides, base_dir=lung.dir)
    problem = lung.problem                         # cached per worker
    model = LoadModel(cfg.physics, problem, lung.hilum)
    level = model.forward_level()
    solver = lung.solver(cfg, model)               # cached per worker and lung; set_body(model.body_direction) if needed
    solver.reset()
    solver.set_regions(level.labels, level.n_solver)
    x = np.array([p.q0])
    out = []
    for k in range(1, frames + 1):
        lam = k / frames
        Us = solver.solve(lung.sign * level.q_solver(x) * lam, p.nu, level.body(x) * lam)
        if Us is None:
            record_failure(lung, seed, lam, solver.stats())
            break                                  # the later frames would be beyond the failure
        U = solver.get_state().reshape(-1, 3).astype(np.float32)
        out.append(dict(lam=lam, U=U, volume_ratio=volume_ratio(problem, Us),
                        barrier=solver.barrier_report(), stats=solver.stats()))
    return p, out
```

Notes:

- **A run is a random config.** Each run = the lung's `eurelaps_lung` config (`lung.json`, never edited) + the overrides drawn from `generate.json` → `sampling` with the run's seed. They are not written as config files (thousands of runs): the drawn values and the overrides themselves go into the run's cache file and the index (section 4.4), and `main_generate.py --show LUNG_ID SEED` prints the equivalent command, `main_predict.py --config lungs/<id>/lung.json --set physics.gravity=... physics.E_Pa=... 'physics.collapse={"q0":...}' --frames 10`, which reproduces that run with the FEM by hand (and in Slicer). The generator does not call `predict.run` itself (it would redo the setup and write a run folder per sample) but the same functions with the solver kept per lung: the same result, much faster (milestone M2 checks it against `predict.run`).
- The solver is built once per (worker, lung): `make_solver` sets up the mesh, the sparsity and the wall field. Per run only the load changes; `set_body(model.body_direction)` when the direction changes (only with `turn = "collapsing"`). Check that a reused solver gives the same result as a fresh one (milestone M2).
- `sign` from one `sign_check` per lung, stored in `prepare_report.json`.
- The frames are the load ramp, each warm-started from the previous: this is how `sequence.make_sequence` works, and it is cheaper than independent solves. A failed frame ends the run; the converged ones are kept.
- `volume_ratio = signed_volume(X_ref + Us, tris) / signed_volume(X_ref, tris)` (`eurelaps_lung.fem.geometry.signed_volume`).
- Record failures with their parameters (a cache file with `status: failed` and the frames that converged, section 4.4: a failed seed is never retried): they show where the model cannot go (high q0 near the barrier, low E with a large slope against the wall) and keep the dataset from being silently biased.
- `max_solve_s` ~60 s (converged solves take ≤ ~3 s on the GPU; failed ones never converge).

### 4.3 Sampling the parameters [decide]

**Independent of the cohort.** The ranges are fixed boxes from the physics and the literature, not the cohort's rules (section 3.2): E log-uniform in the fit bounds (160–16000 Pa at ρ̄ 200, `calibration.FIT_PARAMS`), q0 log-uniform in a range wide enough for 10–95 % collapse (to be set from a few runs on the first prepared lungs, not from the cohort). After a first generation, check that the cohort's fitted (q0, s_g) of `fitE_on003` lie inside the sampled cloud: a diagnostic only, it changes nothing in the training data. The table below was the first suggestion (around the rules): kept for reference, to be replaced by the boxes when the ranges are set.

**Even coverage per lung.** The run `seed` of a lung indexes a point of a scrambled Sobol sequence over the sampled dimensions (`scipy.stats.qmc.Sobol`, scrambled with the lung's seed; the discrete choices, as position class and turn, by stratification on the same coordinates): the first k runs of every lung cover the load space evenly, so a lung with few runs is not a lung with a random corner of the space. Still a pure function of (generation, lung, seed): reproducible.

Suggested starting distributions (to be agreed):

| Parameter | Suggestion | Reason |
|---|---|---|
| E (→ s_g = ρ̄gL/E) | log-uniform within the E rule ± 2 residual SD (`residual_sd` 0.18 in log10) around the rule at a sampled collapse %, clipped to 160–16000 Pa | covers the calibrated model and the fits at a bound (karl10, karl18, karl23) |
| q0 | from the q0 rule at a target collapse % sampled in 15–90 %, × log-normal jitter (SD ~0.15 in log10) | the final load of the ramp; the frames cover the lower loads |
| reference position e_ref | supine `(0, 1, 0)` (the public CTs are supine; check the DICOM patient position) | |
| collapse position e_col | mixture: 50 % supine, 30 % lateral (left / right, the side that puts the operated lung up), 20 % uniform on a cone of 30° around these; tilts around x (Trendelenburg ±20°) | continuous directions, not only four |
| turn | 100 % `inflated`: turned with the lung inflated, then collapsed | the model of `eurelaps_lung` (the positions other than supine come from this); `collapsing` (gravity turned during the collapse) is its model before 2026-12-02, not part of the data (user, 2026-12-14) |
| ν | fixed 0.30 at first; later uniform 0.25–0.40 | 0.30 is the calibrated value |
| φ | from the CT of the lung (fixed per lung) | part of the calibrated model |
| frames | 10 per run, λ = k/10 | each frame a sample |

Remember: the calibration is **supine → supine only**; the other positions are the calibrated model extrapolated. The rule for supine must never change (user).

### 4.4 Cache format

One file per run (not shards): a run is written once, atomically (`<seed>.npz.tmp` → rename), by one worker, so there are no locks, a crashed worker leaves no half file, and the reader never sees a partial run.

```
cache/<generation>/
  generation.json              the generation settings (sampling, frames, max_solve_s, ...) + versions (eurelaps_lung, rules.json hash)
  lungs.json                   lung_id -> folder, n_nodes, hash of lung.json and problem.npz
  runs/<lung_id>/<seed>.npz    one run: its frames and parameters (table below)
  index/<worker>.jsonl         one line per finished run, appended by its worker (lung_id, seed, status, n_frames, parameters, time)
  claims/<lung_id>/<seed>      empty file: a worker is solving it (created with O_EXCL; removed after the write; stale ones older than 2 x max_solve_s x frames are reclaimed)
```

| Field (in `<seed>.npz`) | Shape / type | Meaning |
|---|---|---|
| `lung_id`, `seed` | str, int | provenance (the parameters are a pure function of them and `generation.json`) |
| `status` | str | `ok`, `failed` (the converged frames are kept), `rejected` (filtered, section 5b) |
| `overrides` | str (JSON list) | the `--set` overrides of the run (`main_generate.py --show` prints them as a `main_predict.py` command) |
| `q0`, `s_g`, `E_Pa`, `p0_Pa`, `nu`, `phi` | float | load of the run (`E_Pa`, `p0_Pa` for reporting only: the network does not see them) |
| `e_ref`, `e_col` | (3,) float32 | gravity directions (LPS, unit) |
| `turn` | int8 | 0 inflated, 1 collapsing |
| `lam` | (F,) float32 | the frame fractions (k / frames, k = 1..F) |
| `U` | (F, n, 3) float32 | nodal displacement per frame (mm) |
| `volume_ratio`, `J_min`, `barrier_active_fraction`, `wall_max_penetration_mm` | (F,) float32 | per frame, for filtering and analysis |
| `solver_stats` | str (JSON) | solves, time, failures |

The index is the union of the `index/*.jsonl` files (one per worker: appends never interleave); the DataLoader rereads it at the start of each epoch (section 5b). Size: 10 frames × 1200 nodes × 3 × 4 B ≈ 150 KB per run; 20 000 runs ≈ 3 GB, 20 000 files (fine for the server's file system; `np.load(mmap_mode="r")` reads one frame without the others).

**Reuse rules.** A run is defined by `(generation.json, lung, seed)`. Starting a training or `main_generate.py` on an existing generation folder: same settings → the cache is reused and extended (the workers take the next seeds of each lung that are neither done nor claimed); different settings → error, unless a new `generation` name is given (never a silent mix of two sampling laws or two `eurelaps_lung` versions). A lung whose `lung.json` or `problem.npz` hash changed is refused the same way.

---

## 5. Graph and features

### 5.1 Static graph per lung (`static.npz`, built once in `prepare`; loaded as `LungStatic`, section 15.2)

- `pos (n, 3)`: reference nodes (mm, LPS).
- `edge_index (2, E)`: the unique edges of the tets (6 per tet), both directions.
- `node_type (n,)`: 0 interior, 1 free surface, 2 clamped (a node of a clamped triangle).
- `surf_node (N,)`, `tris (T, 3)` (surface indices), `faces (T, 3)` (volume indices), `clamped_tri (T,)`, `tets (m, 4)`: for the losses and the output surfaces.
- `normal (n, 3)`: area-weighted vertex normal on surface nodes, 0 inside.
- `area_node (n,)`: a third of the adjacent free triangle areas (as `NodalSolver.field_area`), 0 inside.
- `vol_node (n,)`: a quarter of the adjacent tet volumes.
- `wall_gap (n,)`, `wall_dir (n, 3)`: on surface nodes, `phi(X) − wall_field_allow` and `∇phi` from `problem.wall_field()` at the reference (the gap to the cavity wall, negative inside); 0 inside.
- `hilum_dist (n,)`: graph (or geodesic) distance to the nearest clamped node, mm. Cheap and important: the clamp information otherwise needs many message-passing hops (section 6.3).
- `rel_pos (n, 3)`: `pos − hilum_center`, divided by a fixed scale (100 mm).
- `phi` (scalar): the lung's barrier φ.
- `lobe (m,)`: kept, not used.

### 5.2 Per-sample features (computed in the Dataset, cheap)

From the sample's `(q0, s_g, e_ref, e_col, turn, lam, nu)` and the static graph, with **the FEM's own functions** (`config.released_direction`, `fem.load.gravity_terms`: section 15.5):

- `e_A = e_col if turn == inflated else e_ref` (the released gradient), `e_B = e_col`.
- Per triangle: `h = −e_A · centroid`, `h −= area-weighted mean over free triangles`, `L = ptp(h over free)`, `hn = h / L`; `q_tri = lam · (q0 + s_g · hn)` on free triangles, 0 on clamped ones.
- Per node: `q_node` = area-weighted mean of `q_tri` over the node's free triangles (0 inside and on fully clamped nodes).
- Body force density per node: `b = lam · s_g · (e_B − e_A) / L` (zero vector with `turn = inflated` or the same position).

### 5.3 Node input vector (≈ 30 channels)

| Channels | Feature |
|---|---|
| 3 | node type one-hot |
| 3 | `rel_pos` |
| 3 | `normal` |
| 1 | `hilum_dist` / 100 mm |
| 1 | `wall_gap` / 10 mm |
| 3 | `wall_dir` |
| 1 | `q_node` |
| 3 | `b` × L (dimensionless body force) |
| 3 + 3 | `e_ref`, `e_col` (broadcast) |
| 1 | turn |
| 1 | `lam · q0` (broadcast; the uniform part) |
| 1 | `lam · s_g` (broadcast) |
| 1 | ν |
| 1 | φ |

Edge input: `pos_j − pos_i` (3) and its length (1), in mm / 10.

Normalisation: running mean / SD of every input channel and of the output over the training set (as in MeshGraphNets), stored with the model.

### 5.4 Output

`U (n, 3)` in mm, predicted normalised and rescaled. **Hard Dirichlet:** `U[node_type == 2] = 0` after the decoder (mask), so the clamp is exact and never part of the loss.

Derived quantities (for losses, metrics and the user): surface `X_ref + U[surf_node]`, volume ratio (signed volume of the surface, differentiable), collapse % = 100 (1 − ratio).

---

## 5b. Dataset and DataLoader (online training)

How the training gets its samples (user, 2026-12-11): **the list of lungs is static** (the folders of the prepared lungs, given in the training config); **the loads are not**: the training starts the generator workers, which draw random configs (section 4.2) and solve them while the network trains; every solved run goes into the cache (section 4.4), so nothing is solved twice and a restart, or the next experiment, starts from what is there.

### 5b.1 The pieces

| File | Class / function | Job |
|---|---|---|
| `generate/pool.py` | `GeneratorPool(gen_cfg, lungs, cache, device, workers)` | starts / stops the worker processes (subprocesses, 5b.7), `status()` (runs done, failures, runs/h per lung) |
| `generate/worker.py` | `worker_loop(...)` | picks the next (lung, seed) (5b.3), claims it, `generate_run` (4.2), writes `<seed>.npz`, appends a line to its `index/<worker>.jsonl` |
| `data/cache.py` | `Cache(root, generation)` | opens / creates a generation folder (checks `generation.json` and the lung hashes, 4.4); `refresh()` reads the new lines of the `index/*.jsonl` (keeps each file's offset) and returns how many runs are new; `runs(lung_id)`, `counts()`, `wait(...)` |
| `data/static.py` | `load_static(folder)` → `LungStatic` | once per lung and process (`static.npz`), cached |
| `data/dataset.py` | `RunFrameDataset`, `LoadsDataset` | `__getitem__((run_path, frame))` → `Sample` (FEM target); `LoadsDataset` → `Sample` with `U = None` (experiment 3) |
| `data/samplers.py` | `LungBalancedSampler` | yields `(run_path, frame)` descriptors: uniform over lungs, then recent / all runs of the lung (5b.4) |
| `data/features.py`, `normalise.py`, `augment.py`, `collate.py` | | `Sample` → features (5.2, `FeatureSpec`), normalisation, mirror, `Batch` (15.2) |
| `data/__init__.py` | `build_data(cfg, lungs) -> DataSetup` | the only function the trainer calls: split, cache, pool, loaders, validation set |

**The sampler yields descriptors, not indices.** The index of the cache grows during the training; the DataLoader workers (persistent processes) hold copies of the dataset that would go stale. So the index lives only in the main process, in the sampler: it yields `(run_path, frame)`, and `RunFrameDataset.__getitem__` opens that file (a small per-worker LRU of open runs; `np.load(mmap_mode="r")`). The dataset object itself has no state to refresh.

```python
class RunFrameDataset(torch.utils.data.Dataset):
    def __init__(self, statics, spec, augment):            # statics: lung_id -> LungStatic
        self.statics, self.spec, self.augment = statics, spec, augment

    def __getitem__(self, item):
        path, k = item
        r = open_run(path)                                  # LRU per worker
        load = Load(q0=float(r["q0"]), s_g=float(r["s_g"]), lam=float(r["lam"][k]),
                    e_ref=tuple(r["e_ref"]), e_col=tuple(r["e_col"]),
                    turn=TURNS[int(r["turn"])], nu=float(r["nu"]))
        sample = Sample(self.statics[str(r["lung_id"])], load, torch.from_numpy(np.array(r["U"][k])),
                        meta=dict(seed=int(r["seed"]), frame=k, volume_ratio=float(r["volume_ratio"][k]),
                                  J_min=float(r["J_min"][k])))
        return self.augment(sample)                         # mirror with probability 0.5 (train only)


class LungBalancedSampler(torch.utils.data.Sampler):
    def __init__(self, cache, lung_ids, steps, batch_graphs, recent_fraction, recent_runs, keep, seed):
        ...
    def set_epoch(self, epoch):
        self.rng = np.random.default_rng((self.seed, epoch))
    def __len__(self):
        return self.steps * self.batch_graphs
    def __iter__(self):
        lungs = [l for l in self.lung_ids if self.cache.runs(l, self.keep)]
        for _ in range(len(self)):
            runs = self.cache.runs(lungs[self.rng.integers(len(lungs))], self.keep)   # in completion order
            pool = runs[-self.recent_runs:] if self.rng.random() < self.recent_fraction else runs
            run = pool[self.rng.integers(len(pool))]
            yield run.path, int(self.rng.integers(run.n_frames))
```

`DataLoader(dataset, batch_size=batch_graphs, sampler=sampler, collate_fn=collate, num_workers=loader_workers, persistent_workers=True)`.

### 5b.2 One training, from the start

```python
def build_data(cfg, lungs):
    train_ids, val_ids = split_lungs(lungs, cfg.split)                 # by lung, never by sample (section 9)
    cache = Cache(cfg.cache.dir, cfg.cache.generation, gen_cfg, lungs)  # reuse or create (4.4 reuse rules)
    pool = None
    if cfg.source == "online":
        pool = GeneratorPool(gen_cfg, cache, train=train_ids, val=val_ids, **cfg.generate)
        pool.start()
    cache.wait(val_runs=cfg.generate.val_runs_per_lung, train_runs=cfg.warmup.runs_per_lung)  # returns at once if the cache has them
    val_set = frozen_validation(cache, val_ids)                         # the val lungs' seeds 0..k-1, all frames
    normaliser = Normaliser.fit(cache, train_ids, spec) if not resuming else checkpoint.normaliser
    ...
    return DataSetup(train_loader, val_loader, cache, pool, normaliser)

# training/trainer.py
for epoch in range(start, epochs):
    new = data.cache.refresh()                                          # the runs finished during the last epoch
    data.train_loader.sampler.set_epoch(epoch)
    for batch in data.train_loader: ...                                 # steps_per_epoch batches
    validate(data.val_loader)                                           # always the same samples
    log(epoch, new_runs=new, cache=data.cache.counts(), generator=data.pool.status() if data.pool else None)
if data.pool: data.pool.stop()                                          # finishes the runs in progress, then exits
```

- **Epoch = `steps_per_epoch` batches**, not a pass over the data (the data keep growing). The learning-rate schedule, the loss-weight schedules and the checkpoints count epochs of this fixed size.
- **Warm-up:** the training starts when every validation lung has its `val_runs_per_lung` runs and every training lung `warmup.runs_per_lung` (e.g. 5 runs = 50 frames per lung); with a cache already full, immediately.
- **Normalisation statistics** (5.3) are computed once, on the warm-up cache (a few thousand frames are enough for means and SDs), then frozen and stored in the checkpoint. A resumed run reuses them.
- **The generator stops** when every training lung has `target_runs_per_lung` runs (`null`: until the training ends); then the training goes on with the cache only. The pool also stops with the training (Ctrl-C, end, error: `try / finally`).

### 5b.3 What the workers solve next

- Validation lungs first, seeds `0 .. val_runs_per_lung − 1`, then never more: a fixed validation set, the same for every experiment on that generation.
- Then the training lung with the fewest finished runs (ties at random): the lungs grow evenly, and a lung that fails often does not take the workers.
- Seeds of a lung in order (`0, 1, 2, ...`: the Sobol points in order, 4.3), skipping the done and the claimed ones. A failed run counts as done (its seed is not retried; its converged frames are kept, its failure in the index).
- One solver per (worker, lung), kept in an LRU of `solver_cache` lungs per worker (a solver holds the mesh, the CSR pattern and the wall field: ~tens of MB at 10 mm).

### 5b.4 Sampling the training batches

- Uniform over the training lungs that have at least one run, then over the runs of that lung: `recent_fraction` (0.7) of the draws from its last `recent_runs` (20) runs, the rest from all of them; then a frame at random. The new runs are seen soon, the old ones are not forgotten.
- `keep` (status filter): `ok` and the converged frames of `failed` runs by default. Optional thresholds (`max_wall_penetration_mm`, `min_J_margin`) mark frames `rejected` in the sampler, never delete them from the cache; the counts are logged. [decide: default keep all converged frames, as the FEM accepted them]
- A graph of the batch is one (lung, run, frame); the same lung may appear twice in a batch.

### 5b.5 Sources (`data.source`)

| Source | Generator | Targets | Use |
|---|---|---|---|
| `"online"` | started by the training | from the cache | default: the user's idea; experiments 1, 2, 4 |
| `"cache"` | off (read only) | from the cache | a training on a fixed set of runs: reproducible (`data.cache.until`: only the runs finished before that time, or `max_runs_per_lung`), or a second experiment beside the one that generates |
| `"loads"` | off | none (`LoadsDataset`: loads drawn on the fly with the generator's sampling code) | experiment 3 (physics only); its validation reads the cache |

Two trainings on the same generation can run together: one `online`, the others `cache` (they see the runs as they arrive, with `cache.refresh()`).

### 5b.6 Reproducibility

An `online` training is not bit-reproducible (which runs exist at a given epoch depends on the solve times). Each epoch logs `cache.counts()` and the index sizes; `data_seen.jsonl` (run folder) lists, per epoch, how many runs of each lung were in the sampler. For an exact rerun: `"source": "cache"` with `"until"` set to the time of the first run's last epoch, or with `max_runs_per_lung`. The validation set is fixed (5b.3), so the numbers of two experiments are always comparable.

### 5b.7 Processes and devices

- Generator workers: separate processes (`subprocess` running `python -m eurelaps_gnn.generate.worker`, so they can use another interpreter, `generate.python`, section 14.2), `generate.device` (`cuda`, `cuda:1`, `cpu`); torch threads per worker set to `cpu_count / workers` (on the server CPU many jobs slow every solve: `workers` ≤ 4).
- DataLoader workers: `loader_workers` processes, CPU only (read the files, build the features); the batch goes to the training device in the trainer.
- One GPU for both: the FEM workers and the training compete; measure (M2), and with two GPUs put the generator on its own (`"device": "cuda:1"`).

---

## 6. The network: MeshGraphNet (PhysicsNeMo)

### 6.1 Architecture (Pfaff et al., "Learning Mesh-Based Simulation with Graph Networks", ICLR 2021)

- **Encoder:** node MLP and edge MLP to latent width 128 (2 hidden layers, ReLU / SiLU, LayerNorm at the output).
- **Processor:** 15 message-passing blocks, residual: `e_ij ← e_ij + MLP_e([e_ij, v_i, v_j])`, `v_i ← v_i + MLP_v([v_i, Σ_j e_ij])`, separate weights per block.
- **Decoder:** node MLP to 3 (no LayerNorm).
- One shot (load → final U), not autoregressive: the problem is quasi-static and each sample is an equilibrium.

### 6.2 Code base: PhysicsNeMo (user, 2026-12-11)

The models come from **NVIDIA PhysicsNeMo** (`nvidia-physicsnemo`), the base also of MONAI Physio:

- `physicsnemo.models.meshgraphnet.MeshGraphNet` (the model of 6.1), `BiStrideMeshGraphNet` (multiscale: section 6.3), `X-MeshGraphNet` (partitioned large graphs, not needed at ~1200 nodes);
- for the architecture comparison (section 7.4): FNO, DeepONet, PINO, Transolver, GeoTransolver (in recent releases);
- its utilities: distributed training (DDP), checkpoints (`physicsnemo.Module` save / load with the constructor arguments), logging.

Rules:

- **Pin the version** (`nvidia-physicsnemo==<x>` in `pyproject.toml`) and read the API of that version: constructor arguments and the graph type change between releases (the graph models moved from DGL to PyTorch Geometric: the docs have a "Switching from DGL to PyTorch Geometric" page). Wrap the model in `eurelaps_gnn/models/` so that the rest of the code (features, losses, training) does not depend on PhysicsNeMo's graph type.
- The **hard clamp** (`U = 0` on the clamped nodes) and the de-normalisation are applied in our wrapper, after PhysicsNeMo's decoder.
- **Deployment (Slicer):** PhysicsNeMo is a heavy dependency for Slicer's Python. Keep the plain torch MeshGraphNet below with the **same parameter names / layout**, and a converter of the trained PhysicsNeMo weights into it (test: same output to float precision on the validation set); or export (TorchScript / ONNX) if the PhysicsNeMo model supports it in the pinned version. Decide at milestone M9.

### 6.2b Plain torch reference (deployment, and a check of the PhysicsNeMo model)

Plain torch keeps the deployment light (the Slicer extension already has torch). The model only needs `x`, `edge_index`, `edge_attr`.

```python
import torch
from torch import nn


def mlp(n_in, n_hidden, n_out, layers=2, norm=True):
    mods, d = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(d, n_hidden), nn.SiLU()]
        d = n_hidden
    mods.append(nn.Linear(d, n_out))
    if norm:
        mods.append(nn.LayerNorm(n_out))
    return nn.Sequential(*mods)


class Block(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.edge = mlp(3 * h, h, h)
        self.node = mlp(2 * h, h, h)

    def forward(self, v, e, src, dst):
        e = e + self.edge(torch.cat([e, v[src], v[dst]], dim=-1))
        agg = torch.zeros_like(v).index_add_(0, dst, e)            # sum of incoming messages
        v = v + self.node(torch.cat([v, agg], dim=-1))
        return v, e


class MeshGraphNet(nn.Module):
    def __init__(self, n_node_in, n_edge_in, n_out=3, hidden=128, blocks=15):
        super().__init__()
        self.enc_v = mlp(n_node_in, hidden, hidden)
        self.enc_e = mlp(n_edge_in, hidden, hidden)
        self.blocks = nn.ModuleList(Block(hidden) for _ in range(blocks))
        self.dec = mlp(hidden, hidden, n_out, norm=False)

    def forward(self, x, edge_attr, edge_index, clamped):
        src, dst = edge_index
        v, e = self.enc_v(x), self.enc_e(edge_attr)
        for b in self.blocks:
            v, e = b(v, e, src, dst)
        out = self.dec(v)
        return out.masked_fill(clamped[:, None], 0.0)              # u = 0 at the hilum (after de-normalisation: see below)
```

The mask must act on the **physical** displacement: de-normalise first (`U = out · σ_U + μ_U`), then mask; or normalise with μ_U = 0 (recommended: scale only).

Batching: concatenate the graphs of a batch and offset `edge_index` (exactly what `torch_geometric.data.Batch` does).

### 6.3 Reach of the message passing

The lung is ~200–250 mm long; with ~10 mm edges, 15 blocks reach ~150 mm. Equilibrium is global (the clamp, the volume), so:

- `hilum_dist`, `rel_pos` and the broadcast load features give every node global context from the start;
- if the error is concentrated far from the hilum, use PhysicsNeMo's **`BiStrideMeshGraphNet`** (multiscale message passing on a hierarchy of the same mesh), or our own coarse level (a second Netgen mesh with `maxh` ~25 mm, pooling / unpooling by barycentric interpolation), or a **virtual global node** connected to all nodes, or 20–25 blocks.

Start with 15 blocks + the global features; add the coarse level only if the errors call for it (milestone M5).

### 6.4 Alternatives (not first)

- **Conditioning by FiLM:** the global load `(q0, s_g, e_ref, e_col, turn, ν, φ)` through an MLP that scales and shifts the latents of each block, instead of broadcasting it as node features. Try if the broadcast version underfits the load dependence.
- **Equivariant GNN** (E(3), e.g. EGNN): the problem is rotation equivariant only if gravity rotates too; not needed with a fixed LPS frame.

---

## 7. Losses and the three experiments

All experiments use the same splits, the same test set and the same metrics (section 12).

### 7.1 Experiment 1: data only

`L_data = mean over free nodes of |U_pred − U_FEM|² / σ²` (σ = a fixed scale, e.g. 10 mm), optionally with surface nodes weighted ×2 (the surface is what is compared with the real lung).

### 7.2 Experiment 2: data + physics

`L = L_data + λ_phys · L_phys`, with the residual of the **full** FEM equilibrium (section 8):

```
R(U) = f_int(U; ν) + f_pressure(U; q) − b_body + f_wall(U) + f_barrier(U)        (n, 3), zero at equilibrium on free nodes
```

Scaling so that λ_phys is meaningful: divide each node's residual by the diagonal of the reference stiffness (Jacobi), `r_i = R_i / K_ii(U = 0)`, so that `r` is in mm like `U`. `K_ii` = `CollapseResidual.jacobi_scale(ν)` (cached per lung and ν). Then `L_phys = mean over free nodes of |r_i|² / σ²`. Start with λ_phys = 0.1, sweep 0.01–1.

Expected: little change where the data are dense; better behaviour outside the sampled loads and on new geometries; smoother, self-consistent fields.

### 7.3 Experiment 3: physics only

`L = L_phys`, no FEM data (the FEM is used only for validation). Harder:

- the material (GetFEM's compressible Neo-Hookean, `materials.neo_hookean`: `c1 (J^-2/3 I1 − 3) + d1 (J − 1)²`) has `J^-2/3`: an inverted element (J ≤ 0) gives NaN, and J ≤ φ makes the barrier infinite. In the loss: `barrier_floor` (section 8) keeps the barrier finite, the `admissibility` loss term penalises J < φ + margin before it happens, and `CollapseResidual.diagnostics` reports the tets concerned. A field close to the FEM's can already be inadmissible (0.9 × a converged karl04 state puts 9 tets below φ: NEXT.md).
- **Load curriculum:** start with small λ (frame fractions 0.1–0.3), increase during training.
- The follower pressure with a gravity gradient is **not conservative** in general, so an energy ("deep energy method") is available only for a uniform q (`q0` alone: the pressure term is then `p · ΔV`). Use the residual norm in general; the energy variant as an extra experiment for supine with `s_g` small or zero.
- Hard clamp (mask) as in 7.1.

Expected: worse than 1 and 2 on accuracy; interesting as a demonstration that the model can be learned without the solver, and as a regulariser. With a neural operator (7.4) this experiment is a **PINO** (physics-informed neural operator).

### 7.4 Experiment 4: architecture comparison (neural operators)

After experiment 1 works with the MeshGraphNet (milestone M5). Same data, features, splits, losses (experiments 1–3 can be repeated per architecture) and metrics; the output is always U on the FEM mesh nodes, so the physics loss and the hard clamp apply unchanged.

| Model | Source | How it handles our per-patient meshes | Role |
|---|---|---|---|
| MeshGraphNet (+ BiStride) | PhysicsNeMo | message passing on the mesh edges | reference |
| **GINO** (Geometry-Informed Neural Operator, Li et al. 2023) | `neuraloperator` (`neuralop.models.GINO`; not in PhysicsNeMo: check the pinned version's API) | graph kernel (nodes → latent grid), FNO on the grid, graph kernel (grid → mesh nodes); the geometry enters as a **signed distance on a grid** | the main neural operator. The signed distance is already there: `problem.wall_grid` (smoothed signed distance of the wall = inflated surface + 5 mm, 1.5 mm grid, `wall_origin`, `wall_spacing`), resampled to the latent grid (e.g. 64³ over a fixed box around the lung, ~4 mm) |
| **Transolver / GeoTransolver** | PhysicsNeMo (recent releases) | attention over the nodes grouped into learned "physical states" (slices); the mesh as a point set with features | strong on variable geometries; simple to feed (node features of section 5.3, no edges needed) |
| **DeepONet** | PhysicsNeMo | branch net: the global load (q0, s_g, e_ref, e_col, turn, ν, φ) + a geometry code (e.g. PointNet over the surface nodes); trunk net: each node's position and features | cheapest baseline; probably weaker across geometries |
| FNO alone | PhysicsNeMo | needs a regular grid: U voxelised in the box and read back at the nodes | only as part of GINO |
| Geo-FNO | — | needs a map from each lung to a reference grid (a correspondence between lungs) | not planned |

Why it is worth it:

- **global reach:** the FNO inside GINO (and the attention in Transolver) sees the whole lung in one layer, against ~150 mm for 15 MeshGraphNet blocks: the comparison tells whether the MGN's errors far from the hilum are a reach problem;
- **resolution independence:** an operator can be trained on meshes of different resolution and evaluated on another: e.g. a mixture of the production mesh (`maxh` 10) and finer ones, against the non-converged mesh (1–2 mm);
- the physics-only training (7.3) is the PINO setting of the literature.

Limits: neural operators usually need more geometries than GNNs (with a few hundred lungs it is plausible, with a few tens the MGN likely wins); the 3D latent grid costs memory (64³ fine on one GPU, 128³ heavy); contact and the compression limit are smoothed as in the MGN.

Report per architecture: the section 12 metrics, parameters, inference time and memory, training time to a given validation error, and the error against the number of training lungs (learning curve: the decisive plot for few geometries).

---

## 8. Torch versions of the wall, the barrier and the body force

Without them, `TorchFEM.residual` is not zero at a FEM solution where the lung touches the wall or reaches the compression limit, and the physics loss would fight the data.

**They go in `eurelaps_lung`** (user, 2026-12-11), not in the GNN repository: they are the FEM's physics, so they live next to it, are tested against it, and change with it. Module `eurelaps_lung/fem/torch_physics.py` (to be released as `eurelaps_lung` 0.5.0):

**Done (2026-12-11)**, as implemented:

- `TorchWallField(grid, origin, spacing, device, dtype)` / `TorchWallField.from_problem(problem)`: the tricubic B-spline of `wall_field.WallField` in torch (same `ndimage.spline_filter` coefficients), `field(x)` → (φ, ∇φ), differentiable in x; `inside(x)`; points out of the grid take the field at its border.
- `penalty(g, stiffness, eps)`: the wall force law.
- `CollapseResidual(problem, options, sign=1.0, device="cpu", dtype="float64", barrier_floor=None)`, or `CollapseResidual.from_config(cfg, problem, ...)` (the options of `cfg.solver_options()`, as `fit.make_solver`). The mesh is prepared by `solvers/nodal.mesh_arrays` (extracted from `NodalSolver`, shared): U is the core's nodal displacement (`solver.get_state().reshape(-1, 3)`). Methods:
  - `residual(U, q_tri, nu, body=0, body_direction=None)` → (n, 3); `q_tri` = p/E per surface triangle as `load.Level.q_tri` (NaN on the clamped ones), the sign handled inside; `body_direction` = `LoadModel.body_direction`, `body` = `level.body(x)`;
  - `parts(...)` → dict internal / pressure / barrier / body / wall; `free_residual(...)`; `free` (n,) mask of the nodes with free dofs;
  - `jacobi_scale(nu)` → the per-node `K_ii` at rest (section 7.2);
  - `diagnostics(U)` → J_min, inverted tets, tets below φ, tets in the barrier, points out of the wall grid, the largest wall gap;
  - `barrier_floor`: for losses, `J − φ` clamped from below so that the barrier stays finite (the FEM rejects J ≤ φ).
- Only the wall as a smooth field (`wall_update: "potential"`); `"outer"` is refused (a linearisation held by the solver).
- `tests/test_torch_physics.py` (Mac env `lungfem`, karl04 of campaign v3): residual = the torch core's `_assemble_at` to 1e-14 at three states (barrier inactive / thousands of active tets, wall in contact) and away from them, body force, autograd derivative = the core's tangent to 4e-14, B-spline = `WallField` to 1e-15, barrier = `nodal.barrier_terms` to 1e-14, `from_config`; at the FEM solutions the free residual is 6e-10 to 2e-7 of the pressure forces (the Newton tolerance).
- **float32 fixes (2026-12-11, found by the GNN's loss tests):** `TorchFEM` below float64 stores X relative to its centre, and `CollapseResidual` passed those coordinates to the wall field with its absolute origin (wall forces 1e6 off): the field's origin now moves with the centre; and the clamp of the grid coordinate rounded to the last cell's end in float32, so the stencil left the grid: the cell index is clamped too. float64 unchanged. Tests `test_float32` (every term vs float64: 1e-5 of the largest pressure force, 1e-3 for the steep wall and barrier) and `test_wall_field_out_of_grid`.
- `torch` imported at the top of `torch_physics.py` is fine (like `torch_solver.py`): no prediction module imports it (`tests/test_predict.py` checks).

### 8.1 What the terms are (for reference)

```
wall      x_i = X_i + U_i (surface nodes), g_i = phi(x_i) − allow_i, w(g) = k/(2e) (pos(g)² − pos(g − e)²),
          f_i = area_i w(g_i) ∇phi(x_i);  k = physics.wall.stiffness 20 (E/mm), e = physics.wall.eps 0.5 mm
barrier   J = det F, s = pos(φ + onset − J), d = J − φ; energy κ s³ / d (κ 1, onset 0.03); force in closed form
          (nodal.barrier_terms), d clamped to barrier_floor when set
body      body · direction · V_t / 4 on the 4 nodes of every tet, body = lam · s_g, direction = (e_B − e_A) / L
pressure  sign · q_t · (current area vector / 3) on each free triangle's nodes; sign = pressure_sign × the run's sign_check
```

### 8.2 In the GNN repository

- `losses/physics.py` uses `LungStatic.residual(device, dtype)` (one `CollapseResidual` per lung, cached) and loops over the graphs of the batch (section 15.2).
- Training in float32 on the GPU: `CollapseResidual(..., dtype="float32")`; check once that the float32 residual of FEM samples stays well below the loss scale (milestone M4).

---

## 9. Training

- **Splits by patient, never by lung or sample:** the two lungs of a CT always go to the same split (otherwise the validation sees the other lung of a training patient: same body, same scanner, and an inflated score). Train / validation on the public patients (e.g. 85 / 15 % of the patients, stratified by dataset and side), test = the 16 cohort patients (section 12). With several datasets, also **leave-one-dataset-out**: train on all datasets but one, validate on it (the generalisation to another centre / scanner, section 12.3). Mirror (when on, 3.3) only within the training split. `splits.py` writes the split (`split.json`: patient → split) into the run folder and into the cache generation, so every experiment of a generation uses the same one.
- **What a sample is worth:** the frames of a run share the geometry and the trajectory, the runs of a lung share the geometry. The effective size of the data is the number of **patients** (then lungs, then runs); the frames are not independent samples. Every report gives the four numbers (patients, lungs, runs, frames), and the learning curves are made on the patients (section 12.3).
- **Data:** online generation + cache, sampler uniform over lungs then over runs (70 % from the recent ones), epoch = a fixed number of batches, fixed validation set: section 5b.
- **Optimiser:** Adam, lr 1e-4 with exponential decay to 1e-6 (MeshGraphNets), batch 8–32 graphs, gradient clipping 1.0, float32 (float64 only for the physics-loss checks), AMP not at first.
- **Logging:** losses per term, errors per lung in the validation, the fraction of samples with J < φ + onset in the predictions, the collapse % error.
- **Checkpoints:** model + input / output normalisation statistics + the feature specification (channel list and version of `eurelaps_lung`): a model must refuse features built differently.
- **Budget (order of magnitude):** ~100 lungs × ~200 runs × 10 frames = 200 000 samples, ~3 GB. Generator throughput with 4 GPU workers at ~10 s per run: ~1 run/s/4 workers → ~2.5 days for 200 000 samples; start training after the first ~20 000.

---

## 10. User-facing inference: collapse % or pressure → collapsed lung

```
pressure p0 [, E]  -> E = given or PRESSURE_E_PA (1200 Pa); q0 = p0/E; s_g = ρ̄ g L / E
collapse %         -> E = E rule(%), q0 = q0 rule(%) (rules.json); s_g = ρ̄ g L / E
position           -> e_ref (CT), e_col (surgery), turn
          -> features (section 5) -> GNN -> U -> surface, collapse % (reported)
```

- In the evaluation on the cohort the rules are the leave-one-out ones and q0 comes from the GNN search below, not from the q0 rule (section 3.2). For a new patient (not in the cohort) the rules of `rules.json` are used as in `predict.run`.
- With the collapse % as input, the q0 rule replaces the FEM's `find_q0` search. Measure the gap between the requested % and the obtained one on the validation lungs; if it is too large, add a **one-dimensional search on q0 with the GNN** (a few forward passes: milliseconds), the analogue of `find_q0`.
- Keep the same API as `eurelaps_lung.predict.run` (collapse / p0 / E / position / frames), so that the Slicer extension can switch from the FEM to the GNN with one option. The frames are the GNN at `lam = k/N`.
- Always report when the inputs are outside the training ranges (q0, s_g, positions, φ): the GNN extrapolates silently otherwise.

---

## 11. Trainable physical parameters against the real collapsed lungs

Not against the FEM data (there the parameters are fixed: a trainable one would only copy them). Against the **16 real collapsed lungs**, with the GNN frozen and differentiable:

| Level | Trainable | Loss | Equivalent today |
|---|---|---|---|
| A | `q0`, `s_g` per patient | symmetric surface distance between `X_ref + U_GNN` and the collapsed lung (closest points, as `fem.fit.Loss`: plane term + symmetric term) | `main_fit.py` (fit of q0 and E): compare the GNN fit with `fitE_on003` patient by patient (q0, E, ASSD) |
| B | the coefficients of the E and q0 rules (2 + 2 numbers), shared | the same loss summed over the patients | `main_calibrate.py`; leave-one-out as in `loo_on003` |
| C | a small network proposing a load correction from the geometry (smooth pressure field) | the same, with a smoothness penalty | the "network proposing the load" of NEXT.md: may capture the missing load on karl10, karl18, karl23 (mediastinum, diaphragm); a physics change: agree first; needs a GNN trained on non-uniform loads |

Conditions: the optimisation must stay inside the trained ranges (bounds or a penalty on q0, s_g); validate by leave-one-out; with 16 patients keep the number of trainable parameters small (A, B).

---

## 12. Evaluation

### 12.1 Against the FEM (the surrogate's accuracy)

On the validation lungs and on the 16 patients (FEM solves at test loads, generated like the training ones but never trained on):

- nodal error |U_GNN − U_FEM| (mean, 95th percentile, max) in mm, surface and volume;
- collapse % error (GNN volume vs FEM volume);
- errors by load range (q0, s_g), by position, by turn, near the wall (contact nodes) and near the compression limit (J close to φ);
- J_min and the fraction of tets with J < φ + onset in the GNN field (physical admissibility);
- the physics residual of the GNN field (section 8), for all three experiments.

### 12.2 Against reality (the model + surrogate)

On the 16 patients, with the real collapsed lungs:

- **at the fitted loads** (`fitE_on003`: q0, E per patient): ASSD, mean error, against the FEM's numbers (`summary.json` of those runs). The GNN should be within the FEM's error + its own error;
- **in prediction** (collapse % of each patient → **leave-one-out** E rule without that patient → q0 by the GNN search on the collapse % → GNN, supine → supine; section 3.2): ASSD against the FEM prediction made the same way (`loo_on003`) and against the real lung;
- **GNN inverse** (section 11 A): q0 and E per patient against the FEM fits.

The two families of numbers are always reported **apart**: 12.1 measures the surrogate (GNN vs FEM, no reality in it), 12.2 the whole pipeline (model + surrogate vs the real lungs). A good 12.1 says nothing about 12.2 and the reverse.

Use the same functions as the FEM for the surface metrics (`eurelaps_lung.fem.results.target_errors`, `eurelaps_lung.fem.geometry.assd`), so that the numbers are comparable with analysis/results.md. Optionally Dice / HD95 on voxelised surfaces with MONAI metrics (section 13), for readers from imaging.

### 12.3 Generalisation: geometries, datasets, augmentation

The number of geometries is the main limit (section 17), so these are part of the evaluation, not extras:

- **Learning curves on the patients:** train with 10, 20, 40, 80, all training patients (nested subsets, same runs per lung, same steps), error on the same validation patients. And on the runs per lung at a fixed number of patients (10, 50, 200). The first curve says whether more CTs are needed, the second whether more solves are; frames are never the x axis.
- **Per dataset and per scanner** (when the headers allow it): validation errors grouped by `dataset` and `scanner`; the leave-one-dataset-out runs (section 9).
- **Mirror ablation** (3.3): the same experiment with `augment.mirror` false / true; error per side on the validation patients and on the cohort; the left-only → right test. Kept on only if it helps on unseen geometries.
- **Per load condition:** errors binned by q0, s_g, position, turn (12.1), so that a good mean does not hide a part of the load space the training covers badly.

### 12.4 Speed

Time per prediction (GPU, CPU, Mac mps) against the FEM (`predict.run` of the same case).

---

## 13. What to take from MONAI, MONAI Physio, PhysicsNeMo, PyG

| Library | Use it for | Not for |
|---|---|---|
| **MONAI** (`monai`) | image side of the data preparation: `LoadImaged`, `EnsureChannelFirstd`, `Orientationd`, `Spacingd`; segmentation of missing structures with a bundle (`wholeBody_ct_segmentation`, TotalSegmentator classes: lobes, trachea, pulmonary vessels; or VISTA3D: check its label list) if a dataset lacks them; `monai.metrics` (`DiceMetric`, `HausdorffDistanceMetric`, `SurfaceDistanceMetric`) on voxelised lungs for the evaluation; `set_determinism` | the GNN: core MONAI has no graph / mesh networks |
| **MONAI Physio** (`monai-physio` 2026.12.0, Apache-2.0, beta) | reference for how NVIDIA trains MeshGraphNets on organ motion (`monai-physio-train-physicsnemo`, `TrainPhysicsNeMoMGN`, `ProcessPhysicsNeMo`), its Neo-Hookean physics-informed loss (`NeoHookeanResidual`), its 3D Slicer integration (`monai-physio-slicer`); possibly its lung PCA shape model to **synthesise extra lung shapes** for training (they would still need the hilum: map it from the template) | training on our data as is: its surrogates take PCA shape parameters and predict on one template mesh, our meshes are per patient (Netgen); its lung model is breathing, not pneumothorax |
| **PhysicsNeMo** (`nvidia-physicsnemo`, pinned) | **the code base** (user, 2026-12-11): `MeshGraphNet`, `BiStrideMeshGraphNet`, FNO, DeepONet, PINO, Transolver / GeoTransolver; distributed training, checkpoints | deployment in Slicer as is (heavy): convert the weights to the plain torch model of 6.2b, or export |
| **neuraloperator** (`neuraloperator`) | GINO (section 7.4), not in PhysicsNeMo | |
| **PyTorch Geometric** (`torch_geometric`) | the graph type of PhysicsNeMo's graph models in recent releases; `Data`, `Batch`, `DataLoader`; graph utilities (`to_undirected`, k-hop) | required at inference in Slicer (avoid: plain torch model) |

**The physics comes from `eurelaps_lung`, not from these libraries** (user, 2026-12-11): the samples from its FEM, the physics loss from `TorchFEM` + the torch wall / barrier / body force of section 8. Not MONAI Physio's `NeoHookeanResidual` nor a PhysicsNeMo Sym (pointwise PDE, PINN-style) residual: a residual with another discretisation or another Neo-Hookean variant is not zero at our FEM solutions, so the data and physics losses of experiment 2 would disagree and experiment 3 would learn another model than the calibrated one; and neither knows the follower pleural load with the gravity gradient, the cavity wall or the compression limit. PhysicsNeMo provides the models and the training; MONAI the image side; MONAI Physio is a reference (training structure, Slicer integration, possibly its lung shape model), not a dependency.

MONAI pitfall: MONAI's image metadata uses an **RAS** affine by default (ITK reader with `affine_lps_to_ras=True`), while every `eurelaps_lung` surface is **LPS**. Convert explicitly, and write surfaces with `eurelaps_lung.data_io.write_surface(..., "LPS")`, which records the space in the file header.

---

## 14. Two repositories, environment and dependencies

### 14.1 `lung_collapse` and `eurelaps-gnn` (user, 2026-12-11)

A new repository that **depends on** `eurelaps_lung`, not a fork (the same scheme as the Slicer extension `SlicerEurelapsLung`). A fork would copy the FEM, and the two copies would drift: the training data would no longer be the calibrated model that Slicer runs, the physics loss would no longer match the data, the comparison with the cohort fits would lose its meaning.

| Repository | Owns | Does not |
|---|---|---|
| `lung_collapse` (`eurelaps_lung`) | the FEM, the calibration, the rules, the prediction, **the torch physics of section 8** (`fem/torch_physics.py`) | anything about networks |
| `eurelaps-gnn` | data preparation of the public lungs, generator, features, models (PhysicsNeMo), training, evaluation, inference, inverse | modify the FEM: it imports `eurelaps_lung` |

Link:

```toml
# eurelaps-gnn/pyproject.toml: pinned to a tag of lung_collapse (reproducible)
dependencies = ["eurelaps-lung[torch] @ git+https://github.com/edoardoedr/lung_collapse@v0.5.0", ...]
```

```bash
# while developing both: editable install of the local clone (overrides the pin in that env)
pip install -e ../lung_collapse[torch]
```

- A change the GNN needs in the FEM: made in `lung_collapse` (with its tests and docs), released as a new tag (`v0.5.0`, ...), then the pin in `eurelaps-gnn` is bumped.
- Each checkpoint, cache generation and prepared lung records `eurelaps_lung.__version__` (and the git commit when editable); the GNN code refuses to mix runs of different FEM versions (a new generation is needed, 4.4).
- Private GitHub repository: on the server the `git+https` install needs a token or an SSH key (`git+ssh://git@github.com/...`); otherwise clone and install editable.
- A physics experiment that must not enter the main model (e.g. lobes with sliding fissures): a branch of `lung_collapse`, pinned by commit, not a fork.

### 14.2 Environment

- A **new conda env** on the server (`lunggnn`), not `lungfem` (keep the FEM environment stable): Python ≥ 3.11, torch (CUDA build matching the driver: check `nvidia-smi`; MONAI Physio needs CUDA ≥ 12.8 and torch 2.11, only if it is installed), `nvidia-physicsnemo` (pinned; its torch / CUDA requirements decide the torch version), `torch_geometric` (the version PhysicsNeMo asks for), `neuraloperator` (GINO), `monai` (+ `nibabel`, `itk` or `SimpleITK`), `pyarrow` (parquet index), `eurelaps-lung` editable with the server extras (the generator needs the FEM: GetFEM is not needed, the torch core is; Netgen, VTK, pyacvd for `prepare`).
- The generator can also stay in `lungfem` (it only needs `eurelaps_lung`) and write the cache that the `lunggnn` training reads: the simplest split if the environments conflict. With `data.source: "online"` the pool then starts its workers with that interpreter (`data.generate.python`: path of the `lungfem` python; `null` = the training's own), since the workers talk to the training only through the cache files.
- Nothing on the Mac outside `lungct` (CLAUDE.md); training on the server.

---

## 15. Code architecture (`eurelaps-gnn`)

Divide and conquer: each package does one job, talks to the others only through a few small data types (15.2), and knows nothing of the packages below it. Models and losses are **plug-ins** chosen by name from the config (15.3): adding one is one file, one config, one test, and no change to the training loop.

### 15.1 Layers

```
                 configs/*.json ──► config.py (schema, loader, --set, extends)
                                         │
  ┌──────────────┬───────────────┬───────┴───────┬──────────────┬──────────────┬──────────────┐
  prepare/       generate/       data/           models/        losses/        metrics/
  public CT →    prepared lung → cache +         Batch → U      (U, Batch) →   (U, Batch) →
  prepared lung  cache (runs)    static → Batch  (registry)     scalar (reg.)  numbers (reg.)
  (eurelaps_lung (eurelaps_lung  (torch)                        uses eurelaps_lung.fem.torch_physics
   pipeline)      FEM solves)
                                         │
                   training/ (Trainer: loop, optimiser, schedule, checkpoints, logs)
                   evaluation/ (test sets, tables)   inference/ (user API)   inverse/ (section 11)
                                         │
                   main_*.py: thin entry points (parse args → load config → stage.run(cfg))
```

| Package | Job | Depends on | Never |
|---|---|---|---|
| `config.py`, `registry.py`, `versions.py` | schema and loader; the registries; versions of everything (eurelaps_lung, eurelaps_gnn, physicsnemo, torch, git commits) | numpy, json | torch at import |
| `prepare/` | a public CT + labelmaps → a prepared lung folder (surfaces, `eurelaps_lung` config, `problem.npz`, `static.npz`, report) | `eurelaps_lung` (pipeline), VTK / ITK / MONAI | torch, models |
| `generate/` | prepared lungs → runs in the cache (FEM solves); the worker pool the training starts | `eurelaps_lung` (FEM) | models, losses |
| `data/` | cache + static → `Sample` → `Batch`; features; normalisation; splits; samplers; augmentation (section 5b) | torch, `eurelaps_lung.fem.load` formulas | models, losses |
| `models/` | `Batch` → U; one file per model family | torch, PhysicsNeMo / neuraloperator (lazy) | data files, losses |
| `losses/` | (U, `Batch`) → scalar + logs; one file per loss | torch, `eurelaps_lung.fem.torch_physics` | models |
| `metrics/` | (U, `Batch`) → numbers (errors, collapse %, admissibility, ASSD) | torch / numpy, `eurelaps_lung.fem.results` | training |
| `training/` | the loop: optimiser, schedule, mixed loss weights, checkpoints, logs, validation | the registries only (no model or loss by name) | a specific model / loss |
| `evaluation/`, `inference/`, `inverse/` | test sets and tables; the user API (section 10); the fits of section 11 | checkpoints + the packages above | the training loop |

Heavy or optional imports (physicsnemo, neuraloperator, monai, vtk, itk) go **inside** the function or class that uses them, as in `eurelaps_lung` (a test imports every package with them blocked).

### 15.2 The data types between the packages

Small dataclasses in `eurelaps_gnn/types.py`; every package speaks only these.

```python
@dataclass
class LungStatic:                 # one prepared lung, loaded once (data/static.py), cached per process
    lung_id: str
    pos: Tensor                   # (n, 3) reference nodes, mm, LPS
    edge_index: Tensor            # (2, E) tet edges, both directions
    node_type: Tensor             # (n,) 0 interior, 1 free surface, 2 clamped
    tets: Tensor; faces: Tensor; tris: Tensor; surf_node: Tensor; clamped_tri: Tensor
    normal: Tensor; area_node: Tensor; vol_node: Tensor
    wall_gap: Tensor; wall_dir: Tensor; hilum_dist: Tensor; hilum_center: Tensor
    tri_centroid: Tensor; tri_area: Tensor        # for the gravity term (section 5.2)
    phi: float                    # barrier
    side: str                     # "left" | "right"
    patient_id: str; dataset: str; scanner: str | None   # grouping for the splits and the reports (sections 3.1, 9, 12.3)
    mirrored: bool                # an augmented copy (3.3), never in a validation or test set
    config_path: Path             # its eurelaps_lung config (for the physics loss and the FEM)
    versions: dict
    def residual(self, device, dtype) -> CollapseResidual   # built on first use, cached (losses, metrics)

@dataclass
class Load:                       # one sample's load: what the FEM was given (section 1)
    q0: float; s_g: float; lam: float
    e_ref: tuple; e_col: tuple; turn: str          # "inflated" | "collapsing"
    nu: float

@dataclass
class Sample:
    static: LungStatic
    load: Load
    U: Tensor | None              # (n, 3) FEM target; None for physics-only training (experiment 3)
    meta: dict                    # run seed, frame, volume ratio, J_min, ...

@dataclass
class Batch:                      # several samples, graphs concatenated (data/collate.py)
    x: Tensor                     # (N, C_node) node features (FeatureSpec order)
    edge_attr: Tensor             # (E, C_edge)
    edge_index: Tensor            # (2, E) with offsets
    graph: Tensor                 # (N,) graph index of each node;  ptr (B+1,) node offsets
    ptr: Tensor
    clamped: Tensor; free: Tensor; surface: Tensor      # (N,) masks
    y: Tensor | None              # (N, 3) targets, or None
    graphs: list[GraphInfo]       # per graph: key (lung_id, mirrored), load, q per triangle, body force
                                  # (as implemented: not the Samples, whose static arrays would cross the
                                  # DataLoader's process boundary with every batch)
    globals: Tensor               # (B, C_glob) the load per graph (models with FiLM / DeepONet branch)
    def split(self, t) -> list[Tensor]                  # a node tensor per graph (ptr)
```

The physics loss and the metrics work **per graph** (each lung has its own mesh and its own `CollapseResidual`, cached in the main process's `StaticStore`): `for info, U_g in zip(batch.graphs, batch.split(U))`, `store.residual(info.key, device, dtype)`. A graph with an inverted tet (J ≤ 0: `J^-2/3` is NaN) is skipped by the physics residual and counted; the admissibility term brings it back. A batch of 16 graphs of ~1200 nodes is 16 small residuals: fine.

### 15.3 Registries: models, losses, metrics

One mechanism (`registry.py`), the same as the solver cores of `eurelaps_lung` (`fem/solvers/__init__.py`: a name, or `"module:Class"`):

```python
class Registry:
    def __init__(self, kind): self.kind, self._items = kind, {}
    def register(self, name):
        def deco(cls): self._items[name] = cls; cls.registry_name = name; return cls
        return deco
    def get(self, name):
        if ":" in name:                                   # "my_module:MyModel": no registration needed
            mod, cls = name.split(":"); return getattr(importlib.import_module(mod), cls)
        if name not in self._items:
            raise ValueError("unknown %s '%s' (available: %s)" % (self.kind, name, ", ".join(sorted(self._items))))
        return self._items[name]
    def build(self, spec, **context):                     # spec = {"type": ..., "params": {...}}
        cls = self.get(spec["type"])
        params = cls.Params(**spec.get("params", {}))    # a dataclass: unknown keys raise TypeError
        return cls(params, **context)

MODELS, LOSSES, METRICS = Registry("model"), Registry("loss"), Registry("metric")
```

Each component declares its parameters as a dataclass `Params`, so the config is checked like everything else (unknown key = error) and `configs/README.md` can be generated from them.

A fourth registry, `BALANCERS` (implemented 2026-12-11): adaptive multipliers of the loss terms on top of their weights (`"loss": {"balance": {"type": "relobralo" | "softadapt"}}`), rewritten from PhysicsNeMo-Sym's meta-losses with the same rules and defaults. The optimiser is `"module:Class"` too, so PhysicsNeMo's optimisers need no code. PhysicsNeMo's losses are not used: the physics is the FEM's residual (section 8).

**Model interface** (`models/base.py`):

```python
class SurrogateModel(nn.Module):
    @dataclass
    class Params: pass
    def __init__(self, params, spec: FeatureSpec, norm: Normaliser): ...
    def core(self, batch: Batch) -> Tensor:               # implemented by each model: normalised output (N, 3)
        raise NotImplementedError
    def forward(self, batch: Batch) -> Tensor:            # the base class, the same for every model:
        U = self.norm.denormalise_output(self.core(batch))   # physical mm
        return U.masked_fill(batch.clamped[:, None], 0.0)    # hard clamp at the hilum
```

The base class owns what every model must do the same way (normalisation, hard clamp, feature-spec check, save / load with `Params`); a model only writes `core`. PhysicsNeMo's graph type is converted inside the model file (`models/mgn.py` builds the PyG / DGL graph from `batch.edge_index`), so nothing else sees it.

**Loss interface** (`losses/base.py`):

```python
class LossTerm:
    @dataclass
    class Params: pass
    def __init__(self, params, **context): ...
    needs_target = True                                   # data losses; physics losses set False
    def __call__(self, U: Tensor, batch: Batch) -> tuple[Tensor, dict]:   # (scalar, numbers to log)
        raise NotImplementedError
```

**Where the losses come from** (user's question, 2026-12-11): not from PhysicsNeMo. The data loss is a few lines of torch (a masked, weighted MSE: nothing to import); the physics losses are ours by necessity, on `eurelaps_lung.fem.torch_physics.CollapseResidual` (section 13: a residual of another discretisation is not zero at our FEM solutions). PhysicsNeMo gives the models and the training utilities. Should a PhysicsNeMo (or other) loss be wanted later, it is one `LossTerm` wrapping it, or `"type": "module:Class"` in the config.

The total loss is a **list of weighted terms** from the config (`losses/composite.py`), each weight optionally scheduled (constant, linear ramp, step): experiment 1 = one data term, 2 = data + physics, 3 = physics only, and any other mix without code. The trainer refuses a term with `needs_target` when the data source gives no targets.

**Metrics** use the same pattern (`metrics/`): `nodal_error`, `surface_error`, `collapse_percent_error`, `admissibility` (J_min, tets below φ, via `CollapseResidual.diagnostics`), `physics_residual`, `assd_real` (against a real collapsed lung, test patients only).

Initial registered components:

| Registry | Name | File | Section |
|---|---|---|---|
| models | `mgn_physicsnemo`, `bistride_mgn_physicsnemo` | `models/mgn.py` | 6.2, 6.3 |
| | `mgn_torch` | `models/mgn_torch.py` (+ weight converter) | 6.2b |
| | `gino`, `transolver`, `deeponet` | `models/gino.py`, `models/transolver.py`, `models/deeponet.py` | 7.4 |
| losses | `data_mse` (surface weight, scale) | `losses/data.py` | 7.1 |
| | `physics_residual` (Jacobi scaling, `barrier_floor`) | `losses/physics.py` | 7.2, 7.3 |
| | `physics_energy` (uniform q only) | `losses/physics.py` | 7.3 |
| | `admissibility` (penalty on J < φ + margin) | `losses/physics.py` | 7.3 |
| metrics | as above | `metrics/*.py` | 12 |

### 15.4 Adding a model or a loss

1. **One file** in `models/` (or `losses/`): a class with its `Params` dataclass and `core` (or `__call__`), decorated `@MODELS.register("my_model")`; import it in `models/__init__.py` (or skip the registration and give `"type": "eurelaps_gnn.models.my_file:MyModel"` in the config: same as `"core": "numpy_core:NumpySolver"` in `eurelaps_lung`).
2. **One config**: `configs/train/<exp>.json` with `"model": {"type": "my_model", "params": {...}}` (usually `"extends": "base.json"` + the model section).
3. **One test**: `tests/test_models.py` / `tests/test_losses.py` run every registered component through the same **contract checks**: output shape, hard clamp exactly zero, finite gradients, save → load gives the same output, the feature-spec check refuses a wrong spec; losses: zero (or minimal) on the FEM's own U for the physics terms, gradient finite, logs present. A new component passes them without writing new test code (the tests loop over the registry).
4. A line in `configs/README.md` (generated from `Params`) and in the model / loss table above.

No change to `training/`, `data/`, `evaluation/`.

### 15.5 Features: one versioned specification

`data/features.py` builds the node / edge / global inputs from (`LungStatic`, `Load`) following a `FeatureSpec`:

```python
@dataclass(frozen=True)
class FeatureSpec:
    version: int
    node: tuple[str, ...]      # e.g. ("type_onehot", "rel_pos", "normal", "hilum_dist", "wall_gap", "wall_dir",
                               #       "q_node", "body", "e_ref", "e_col", "turn", "q0", "s_g", "nu", "phi")
    edge: tuple[str, ...]      # ("rel", "length")
    globals: tuple[str, ...]   # ("q0", "s_g", "e_ref", "e_col", "turn", "nu", "phi")
```

- Each name is one small function `(static, load) → tensor` in a dict `NODE_FEATURES`: adding a feature = one function + a new spec version; old checkpoints keep working with their own spec.
- The spec is stored in every checkpoint; a model refuses a batch built with another spec.
- The gravity part (`q_node`, `body`) is the FEM's own code (user, 2026-12-11; done in `eurelaps_lung`, as `nodal.mesh_arrays`): `eurelaps_lung.config.released_direction(e_ref, e_col, turn)` → e_A, then `eurelaps_lung.fem.load.gravity_terms(centroids, areas, free, e_A, e_col)` → (`hn` per triangle, `L`, `body_direction`), with centroids and areas from `eurelaps_lung.fem.geometry.tri_geometry(X_surface, tris)` (computed once per lung in `prepare`). `LoadModel` calls the same function (`tests/test_steps.py::test_gravity_terms`: bit for bit the former inline formula, named positions, both turns, an arbitrary direction). The sample's load is then `q_tri = lam (q0 + s_g hn)` on the free triangles and the body force `lam s_g body_direction` per unit volume.

### 15.6 Entry points and how everything is called

The `lung_collapse` habit: one `main_*.py` per stage, `--config FILE`, `--set key=value`, a run folder with `config_used_*.json` and logs. Each `main_*.py` is ~20 lines: parse, `config.load(...)`, `runner.start(cfg, name)` (logging, versions, config_used), `stage.run(cfg)`.

```bash
# 1. prepare the public lungs (once; Mac env lungct or server)
python main_prepare.py --config configs/datasets/<dataset>.json [--lungs ID ...] [--jobs 4]
# 2. (optional) pre-fill the cache without training (stop and restart any time: it extends the cache);
#    main_train.py with data.source "online" starts the same workers itself
python main_generate.py --config configs/generate.json --lungs '/home/jovyan/Dataset_Lungs/GNN/lungs/*' [--set workers=4]
python main_generate.py --config configs/generate.json --show LUNG_ID SEED   # the main_predict.py command of one run
# 3. train (one experiment = one config)
python main_train.py --config configs/train/exp2_data_phys.json [--set loss.terms.1.weight=0.3 run_name=exp2_w03] [--resume]
# 4. evaluate a checkpoint on a test set
python main_evaluate.py --config configs/evaluate.json --run exp2_mgn [--checkpoint best]
# 5. predict (the API of eurelaps_lung.predict.run)
python main_infer.py --run exp2_mgn --lung configs/lungs/<id>.json --collapse 50 | --p0 300 [--position left_lateral] [--frames 10]
# 6. inverse on the real lungs (section 11)
python main_inverse.py --config configs/inverse.json --run exp2_mgn
```

The same stages are functions for notebooks: `from eurelaps_gnn import train; train.run(config_dict_or_path, overrides=[...])`.

### 15.7 Folders

```
eurelaps-gnn/                                      (the repository)
  pyproject.toml, README.md, CLAUDE.md, NEXT.md
  main_prepare.py  main_generate.py  main_train.py  main_evaluate.py  main_infer.py  main_inverse.py
  configs/
    README.md                                      (generated from the dataclasses: every key, meaning, range)
    datasets/<dataset>.json
    generate.json
    train/base.json, exp1_data.json, exp2_data_phys.json, exp3_phys.json, exp4_gino.json, ...
    evaluate.json, inverse.json
  eurelaps_gnn/
    __init__.py  config.py  registry.py  types.py  versions.py  runner.py
    prepare/     export_surfaces.py  lung_config.py  run_pipeline.py  static.py  report.py
    generate/    sampling.py  worker.py  pool.py
    data/        __init__.py (build_data)  cache.py  static.py  features.py  normalise.py  dataset.py  collate.py  splits.py  samplers.py  augment.py
    models/      __init__.py  base.py  mgn.py  mgn_torch.py  gino.py  transolver.py  deeponet.py
    losses/      __init__.py  base.py  composite.py  data.py  physics.py
    metrics/     __init__.py  base.py  errors.py  physics.py  surface.py
    training/    trainer.py  optim.py  checkpoint.py  logging.py
    evaluation/  run.py  tables.py
    inference/   predict.py  convert.py (PhysicsNeMo -> plain torch)
    inverse/     fit.py
  tests/
    test_config.py  test_registry.py  test_types.py  test_features_vs_loadmodel.py  test_mirror.py
    test_collate.py  test_models.py (contract, every registered model)  test_losses.py (contract, every loss)
    test_generate.py (solver reuse = fresh)  test_cache.py (claims, atomic writes, reuse rules, two writers)  test_sampler.py  test_imports.py (optional libraries blocked)

<data root>/ (server, e.g. /home/jovyan/Dataset_Lungs/GNN)
  lungs/<lung_id>/           eurelaps_lung output_dir (ct/, fem/setup/problem.npz, ...) + lung.json (its config)
                             + static.npz + prepare_report.json
  cache/<generation>/        generation.json, lungs.json, runs/<lung_id>/<seed>.npz, index/<worker>.jsonl, claims/ (section 4.4)
  runs/<run_name>/           config_used_train.json, versions.json, logs/train.log, metrics.csv,
                             data_seen.jsonl, checkpoints/{last,best}.pt (model Params + state + FeatureSpec + normaliser + versions),
                             eval/<test_set>/{summary.json, per_lung.csv, per_sample.parquet},
                             infer/<lung_id>/ (surfaces, frames: the layout of eurelaps_lung runs, Slicer loader)
```

`static.npz` (numpy) rather than `static.pt`: readable without torch, and by `prepare` on the Mac.

---

## 15b. Configs (JSON, the conventions of `lung_collapse`)

Same rules as `eurelaps_lung/config.py`:

- JSON; dataclasses in `eurelaps_gnn/config.py` (stages) and in each component (`Params`); **unknown keys raise an error**; keys starting with `_` are comments;
- paths relative to the JSON file;
- `--set section.key=value` (value parsed as JSON, else a string; list items by index: `loss.terms.1.weight=0.3`): reuse `eurelaps_lung.config.apply_overrides`, extended to list indices;
- **`"extends": "base.json"`** (deep merge, the child wins; lists replaced, not merged): the experiments share one base and differ by a few lines;
- every run writes `config_used_<stage>.json` (after `extends` and the overrides: the full config) and `versions.json`;
- a new or changed key: its dataclass, `configs/README.md` (generated), and `README.md` if user-visible.

**Per-lung configs are `eurelaps_lung` configs.** `main_prepare.py` writes `lungs/<lung_id>/lung.json` from `eurelaps_lung.predict.default_config()` (the calibrated model) with the lung's inputs, `output_dir`, `physics.emphysema`: the format of the cohort's `configs/<p>.json`, so any lung can be run by hand with `main_predict.py --config .../lung.json --collapse 50` of `lung_collapse`. The generator adds `--set` overrides (gravity, E, q0, ν), never edits the file.

```json
// configs/datasets/<dataset>.json
{
  "_comment": "one public dataset: where the CTs and labelmaps are, which label is what",
  "name": "<dataset>",
  "root": "/home/jovyan/Dataset_Lungs/public/<dataset>",
  "ct_glob": "*/ct.nii.gz",
  "labels": {"lung_left": 1, "lung_right": 2, "airways": 3, "arteries": 4, "veins": 5,
             "lobes": {"LUL": 10, "LLL": 11, "RUL": 12, "RML": 13, "RLL": 14}},
  "space": "LPS",
  "position": "supine",
  "emphysema": {"rule": "laa_threshold", "laa_percent": 10.0},
  "lung_config": {"_comment": "--set overrides on eurelaps_lung.predict.default_config() (mesh size, ...)",
                  "overrides": ["fem_setup.mesh_size_mm=10"]},
  "output_dir": "/home/jovyan/Dataset_Lungs/GNN/lungs"
}
```

```json
// configs/generate.json
{
  "_comment": "the generation law: what a run is (it defines the cache generation; the lungs and the workers are given by main_train.py or main_generate.py)",
  "frames": 10,
  "max_solve_s": 60,
  "seed": 0,
  "sampling": {
    "collapse_percent": {"dist": "uniform", "range": [15, 90]},
    "E": {"dist": "rule_lognormal", "sd_log10": 0.18, "clip_Pa": [160, 16000]},
    "q0": {"dist": "rule_lognormal", "sd_log10": 0.15},
    "reference": "supine",
    "collapse_position": {"mixture": [["supine", 0.5], ["lateral_up", 0.3], ["cone30", 0.2]],
                          "tilt_x_deg": [-20, 20]},
    "turn": {"inflated": 0.8, "collapsing": 0.2},
    "nu": 0.30
  }
}
```

```json
// configs/train/base.json
{
  "output_dir": "/home/jovyan/Dataset_Lungs/GNN/runs",
  "device": "cuda",
  "dtype": "float32",
  "seed": 0,
  "data": {
    "source": "online",
    "lungs": ["/home/jovyan/Dataset_Lungs/GNN/lungs/*"],
    "exclude": [],
    "split": {"by": "patient", "val_fraction": 0.15, "stratify": ["dataset", "side"], "hold_out_dataset": null, "seed": 0},
    "cache": {"dir": "/home/jovyan/Dataset_Lungs/GNN/cache", "generation": "gen_v1", "until": null, "max_runs_per_lung": null},
    "generate": {"config": "../generate.json", "workers": 4, "device": "cuda", "solver_cache": 4, "python": null,
                 "val_runs_per_lung": 10, "target_runs_per_lung": 200},
    "warmup": {"runs_per_lung": 5},
    "sampler": {"recent_fraction": 0.7, "recent_runs": 20, "keep": ["ok", "failed"],
                "max_wall_penetration_mm": null, "min_J_margin": null},
    "steps_per_epoch": 2000,
    "augment": {"mirror": false, "_comment": "an ablation (GNN_PLAN.md 3.3, 12.3)"},
    "batch_graphs": 16,
    "loader_workers": 4
  },
  "features": {"version": 1},
  "model": {"type": "mgn_physicsnemo", "params": {"hidden": 128, "blocks": 15, "aggregation": "sum"}},
  "loss": {"terms": [{"type": "data_mse", "weight": 1.0, "params": {"scale_mm": 10.0, "surface_weight": 2.0}}]},
  "optim": {"type": "adam", "lr": 1e-4, "lr_final": 1e-6, "epochs": 200, "clip": 1.0},
  "validate": {"every_epochs": 1, "metrics": ["nodal_error", "collapse_percent_error", "admissibility"]},
  "checkpoint": {"keep": ["last", "best"], "best_by": "val/nodal_error_mean"}
}
```

```json
// configs/train/exp2_data_phys.json
{
  "extends": "base.json",
  "run_name": "exp2_mgn",
  "loss": {"terms": [
    {"type": "data_mse", "weight": 1.0, "params": {"scale_mm": 10.0, "surface_weight": 2.0}},
    {"type": "physics_residual", "weight": {"schedule": "linear", "from": 0.0, "to": 0.1, "epochs": [0, 20]},
     "params": {"scaling": "jacobi", "scale_mm": 10.0, "barrier_floor": 1e-3}}
  ]}
}
```

```json
// configs/train/exp3_phys.json
{
  "extends": "base.json",
  "run_name": "exp3_mgn_phys",
  "data": {"source": "loads", "_comment": "no FEM: loads sampled on the fly (data.generate.config -> sampling), no targets; validation from the cache", "curriculum": {"lam": {"from": 0.2, "to": 1.0, "epochs": [0, 50]}}},
  "loss": {"terms": [{"type": "physics_residual", "weight": 1.0, "params": {"scaling": "jacobi", "barrier_floor": 1e-3}},
                     {"type": "admissibility", "weight": 0.1, "params": {"margin": 0.01}}]}
}
```

```json
// configs/train/exp4_gino.json
{
  "extends": "base.json",
  "run_name": "exp4_gino",
  "model": {"type": "gino", "params": {"grid": 64, "box_margin_mm": 20, "fno_modes": 16, "hidden": 64}}
}
```

Note the **data source** of experiment 3: physics-only training needs no FEM solves at all, only loads; `data.source: "loads"` samples them on the fly with the generator's sampling code (cheap), so no generator is started. The validation still uses the FEM runs of the cache (the fixed validation set, 5b.3). The sources are in section 5b.5.

(JSON has no comments: the `// file` lines above only name the file; in the files use `_comment` keys.)

---

## 16. Milestones with acceptance tests

| # | Milestone | Done when |
|---|---|---|
| M0 | Decisions: datasets, mesh size (3.1), emphysema rule, sampling ranges, test protocol, PhysicsNeMo version / environment (`gravity_terms` in `eurelaps_lung`: decided and done 2026-12-11) | written in this file / NEXT.md |
| M0a | Skeleton of `eurelaps-gnn`: `config.py` (+ `extends`, `--set` with list indices), `registry.py`, `types.py`, `versions.py`, `runner.py`, `main_*.py` stubs; contract tests for models / losses running on a dummy model and a dummy loss | **done 2026-12-11** (with the real components instead of dummies: Lung_GNN/NEXT.md) |
| M0b | `eurelaps_lung` 0.5.0: `fem/torch_physics.py` + `tests/test_torch_physics.py` (in `lung_collapse`), tag `v0.5.0` | **code and tests done 2026-12-11** (Mac env `lungfem`, section 8); release / tag pending |
| M1 | `prepare` on 5 public lungs (10 lungs with both sides) | pipeline passes; `ct` values plausible; node counts ~1000–2000; one solve converges per lung |
| M2 | Generator and cache | a reused solver gives the same U as a fresh one (≤ 1e-8 mm) and as `main_predict.py` with the `--show` overrides of the run; 1000 runs; failure table; throughput measured, alone and beside a training on the same GPU; two writers on one cache never solve the same seed; a killed worker leaves no partial file; a restart reuses the cache | **on the Mac 2026-12-11** (karl04: reused = fresh exactly, two processes, reuse rules); server throughput and the `--show` check against `main_predict.py` pending |
| M2b | Dataset and DataLoader (section 5b) | `main_train.py` with a dummy model on `online`: warm-up, refresh between epochs (new runs reach the sampler), fixed validation set, lung balance of the draws, `cache` source with `until` gives the same batches twice | **done on the Mac 2026-12-11** (online / cache / loads, resume) |
| M3 | Features (`FeatureSpec` v1) | `features.py` q per triangle and body force equal `LoadModel` (`level.q_tri`, `body_direction · body`) to 1e-12 on 50 samples, all positions and both turns; mirror test (mirrored sample = solve of the mirrored problem, ≤ 1e-6 mm on one case) | **done 2026-12-11**: bit for bit on 6 cases; the mirrored frame's residual = the original's |
| M4 | Losses `data_mse`, `physics_residual`, `admissibility` (registered, contract tests) | on cached FEM samples the physics loss of the FEM's own U is at the M0b level, in float64 and float32; Jacobi scaling gives residuals in mm | **done 2026-12-11**: 9.7e-7 mm (float64), 1.3e-6 mm (float32, after two float32 fixes of `torch_physics`: section 8) |
| M5 | Experiment 1 | validation nodal error and collapse % error reported (patients / lungs / runs / frames given); learning curve on the patients; mirror ablation; decision on multiscale / more blocks |
| M6 | Experiments 2 and 3 | same table; λ_phys sweep |
| M6b | Experiment 4: GINO, Transolver, DeepONet against the MGN | same table + time, memory, learning curve against the number of training lungs |
| M7 | Test on the 16 patients | section 12 tables, surrogate vs FEM (12.1) and pipeline vs reality with leave-one-out rules (12.2) reported apart; in analysis/results.md of this repository |
| M8 | Inverse with the GNN (section 11 A, then B) | q0 and E per patient vs `fitE_on003`; leave-one-out vs `loo_on003` |
| M9 | Inference API + Slicer option | `infer.run` with the API of `predict.run`; the chosen model in plain torch (converted weights, same output as PhysicsNeMo to float precision) or exported; timing |

---

## 17. Risks and known limits

- **Few geometries: the main limit.** The generalisation is limited by the number of patients, not of loads or frames (hundreds of thousands of frames are a few hundred independent geometries). Splits by patient (and by dataset), learning curves on the patients (12.3), coverage balanced per lung (Sobol, 4.3; sampler, 5b.4); the mirror only if its ablation helps; MONAI Physio's shape model as a possible source of more shapes.
- **The cohort is not fully independent of the model:** the rules were fitted on it. Leave-one-out rules in the prediction test (3.2); an external pneumothorax set is the only fully independent test.
- **Domain gap** cavity (cohort) vs inflated lung (public): report both.
- **The surrogate inherits the model:** mesh not converged (1–2 mm), one homogeneous body (no fissures), rigid wall, clamp at the hilum only, calibration supine → supine only; the missing load on karl10, karl18, karl23 (NEXT.md "Limitations").
- **Failures bias the data:** the FEM fails near the barrier and at low E against the wall; keep the failure table and check the coverage of the parameter space.
- **Contact and the compression limit are sharp:** the GNN will smooth them; measure the errors there separately; the physics loss (experiment 2) should help.
- **Extrapolation:** outside the trained ranges the GNN gives plausible but wrong shapes; the inference must warn.
- **Versioning:** a model is tied to the `eurelaps_lung` version, the rules file and the mesh settings it was trained with; store them in the checkpoint and check them at load time.
