# GNN surrogate of the lung-collapse FEM: implementation plan

Plan for a **separate repository** (working name `eurelaps-gnn`) that trains a graph neural network to reproduce the forward FEM model of this repository (`eurelaps_lung` 0.4.0) and then uses it on the real patients. Decisions taken with the user on 2026-12-09/10 (NEXT.md, "Towards the GNN"); the open points are marked **[decide]**.

Contents:
1. Goal and principle
2. What the FEM gives (exact API of `eurelaps_lung`)
3. Data: public lungs for training, the 16 patients for testing
4. Sample generation: forward solves only, continuous, buffered on disk
5. Graph and features (network input / output)
6. The network: PhysicsNeMo MeshGraphNet (+ a plain torch reference for deployment)
7. Losses: data, physics, physics only; architecture comparison (neural operators)
8. Torch versions of the wall and the barrier (needed by the physics loss)
9. Training
10. User-facing inference: collapse % or pressure → collapsed lung
11. Trainable physical parameters against the real collapsed lungs
12. Evaluation
13. What to take from MONAI, MONAI Physio, PhysicsNeMo, PyG
14. Two repositories (dependency, not fork), environment and dependencies
15. Repository layout; 15b. Configs (JSON)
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

- `eurelaps_lung.fem.solvers.torch_solver.TorchFEM(nodes, tets, faces, material="neo_hookean")`: differentiable `residual(U, fq, nu) = internal_forces(U, nu) + pressure_forces(U, fq)`, `(n, 3)`, any device / dtype; `fq` = pressure per face **with the sign** (`pressure_sign` of `state.npz` × the `sign_check` sign: check on a FEM solution, section 8.4).
- Not in torch yet: the wall (`nodal.NodalSolver._field_wall`, `wall_field.WallField`, `wall_field.penalty`), the barrier (`nodal.barrier_terms`), the body force (`R -= body * body_vec`, `body_vec` = `direction · V_t / 4` on each tet's nodes). Section 8 ports them.

### 2.5 Rules (user-facing conversion)

`eurelaps_lung/data/rules.json` (read by `eurelaps_lung.predict.rules()`, `eurelaps_lung.calibration.load_rules()`): the **E rule** `log10 E = a + b · collapse%` (a 3.5183, b −0.013229, ρ̄ 200, ν 0.30, collapse 23–86 %) and the **q0 rule** (`log10 q0 = a + b · collapse%`). `predict.estimate(collapse=..., p0=..., E=...)` returns the matching (E, q0, p0, collapse %). `predict.PRESSURE_E_PA` = 1200 Pa is the E of pressure-driven predictions.

---

## 3. Data

### 3.1 Training lungs: public CT datasets

The user has public datasets with **CT + lung + lobes + vessels (+ airways)**. **[decide]** which datasets (names, licences, formats). Per CT, two lungs (left and right), each a separate case.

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
- **Mesh.** Use the same `geometry` / `fem_setup` settings as the calibration (ACVD `target_nodes` 480, Netgen `maxh` 10, `optsteps3d` 10). The mesh is not converged (analysis/results.md: 1–2 mm mean against a fine mesh): the GNN learns that discretisation; fine, but say so.

### 3.2 Test lungs: the 16 cohort patients

`/home/jovyan/Dataset_Lungs/{HD_dataset/FEM_v3_HD, CZ_dataset/FEM_v3_CZ}/<p>/` (Netgen setups, hilum on the inflated lung, barrier onset 0.03). Each has a real collapsed lung (`problem.target_points / target_tris`), the fits `fitE_on003` (q0, E per patient) and the leave-one-out runs `loo_on003`. **Never train on them** (not even their loads: the test is per patient).

### 3.3 Augmentations that need no new solve

The FEM is isotropic and homogeneous, so these transforms of a solved sample are exact solutions of the transformed problem:

- **Mirror left ↔ right** (x → −x in LPS): mirror the nodes, the displacement, the wall-field features and the gravity vectors (their x component); flip the tet and triangle orientation (swap two indices) so that volumes stay positive. A left lung becomes a plausible right lung.
- **Rigid rotation** of everything (geometry, U, gravity vectors, wall gradients): exact, but anatomically the LPS frame is meaningful (gravity is given in it). Use small rotations only (±10°), as a robustness augmentation, or none.

---

## 4. Sample generation: forward solves only, continuous, buffered on disk

No fits: the calibrated forward model of `eurelaps_lung` (the same as `predict.run` and the Slicer extension), driven by sampled loads.

### 4.1 Architecture

```
prepare (once per lung, offline)  ->  lungs/<lung_id>/{problem.npz, setup_summary.json, ct_values.json, static.pt, prepare_report.json}
generator workers (continuous)    ->  buffer/<shard>.npz  (+ buffer/index.parquet)
training                           <-  reads the buffer (all of it, or a sliding window), never waits for a solve
```

- **Why a buffer and not solves inside the DataLoader:** a solve takes ~2–60 s on the server (analysis/results.md), some fail; the GNN consumes hundreds of samples per second. Solving inside the DataLoader would leave the GPU idle and redo the same solves each epoch. The buffer keeps the user's idea (new data all the time, nothing generated in advance) without the idle GPU.
- **Size:** a sample is `U` (n × 3 float32, ~1200 nodes → ~15 KB) plus ~20 numbers; the mesh is stored once per lung. 100 000 samples ≈ 1.5 GB.
- **Determinism:** each run has a seed `(lung_id, run_index)`; its parameters are a pure function of the seed, so the buffer can be regenerated or extended reproducibly.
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

- The solver is built once per (worker, lung): `make_solver` sets up the mesh, the sparsity and the wall field. Per run only the load changes; `set_body(model.body_direction)` when the direction changes (only with `turn = "collapsing"`). Check that a reused solver gives the same result as a fresh one (milestone M2).
- `sign` from one `sign_check` per lung, stored in `prepare_report.json`.
- The frames are the load ramp, each warm-started from the previous: this is how `sequence.make_sequence` works, and it is cheaper than independent solves. A failed frame ends the run; the converged ones are kept.
- `volume_ratio = signed_volume(X_ref + Us, tris) / signed_volume(X_ref, tris)` (`eurelaps_lung.fem.geometry.signed_volume`).
- Record failures with their parameters (`buffer/failures.parquet`): they show where the model cannot go (high q0 near the barrier, low E with a large slope against the wall) and keep the dataset from being silently biased.
- `max_solve_s` ~60 s (converged solves take ≤ ~3 s on the GPU; failed ones never converge).

### 4.3 Sampling the parameters [decide]

Suggested starting distributions (to be agreed):

| Parameter | Suggestion | Reason |
|---|---|---|
| E (→ s_g = ρ̄gL/E) | log-uniform within the E rule ± 2 residual SD (`residual_sd` 0.18 in log10) around the rule at a sampled collapse %, clipped to 160–16000 Pa | covers the calibrated model and the fits at a bound (karl10, karl18, karl23) |
| q0 | from the q0 rule at a target collapse % sampled in 15–90 %, × log-normal jitter (SD ~0.15 in log10) | the final load of the ramp; the frames cover the lower loads |
| reference position e_ref | supine `(0, 1, 0)` (the public CTs are supine; check the DICOM patient position) | |
| collapse position e_col | mixture: 50 % supine, 30 % lateral (left / right, the side that puts the operated lung up), 20 % uniform on a cone of 30° around these; tilts around x (Trendelenburg ±20°) | continuous directions, not only four |
| turn | 80 % `inflated` (the operating room), 20 % `collapsing` | `inflated` is the default and the clinical case |
| ν | fixed 0.30 at first; later uniform 0.25–0.40 | 0.30 is the calibrated value |
| φ | from the CT of the lung (fixed per lung) | part of the calibrated model |
| frames | 10 per run, λ = k/10 | each frame a sample |

Remember: the calibration is **supine → supine only**; the other positions are the calibrated model extrapolated. The rule for supine must never change (user).

### 4.4 Shard format

One `.npz` per worker and time window (e.g. 500 runs): arrays concatenated over samples plus an index table.

| Field | Shape / type | Meaning |
|---|---|---|
| `lung_id` | (S,) str | which lung (static graph in `lungs/<lung_id>/static.pt`) |
| `run_seed`, `frame` | (S,) int | provenance |
| `q0`, `s_g`, `lam` | (S,) float32 | load of the run and the frame fraction (the sample's load is `lam · q0`, `lam · s_g`) |
| `E_Pa`, `p0_Pa` | (S,) float32 | for reporting only (the network does not see them) |
| `e_ref`, `e_col` | (S, 3) float32 | gravity directions (LPS, unit) |
| `turn` | (S,) int8 | 0 inflated, 1 collapsing |
| `nu`, `phi` | (S,) float32 | |
| `U` | object array of (n_lung, 3) float32 | nodal displacement (mm) |
| `volume_ratio` | (S,) float32 | V/V0 of the surface |
| `J_min`, `barrier_active_fraction`, `wall_max_penetration_mm` | (S,) float32 | for filtering and analysis |

The index (`index.parquet`: shard, row, lung_id, parameters) lets the dataset sample by lung, by parameter range or by recency.

---

## 5. Graph and features

### 5.1 Static graph per lung (`static.pt`, built once in `prepare`)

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

From the sample's `(q0, s_g, e_ref, e_col, turn, lam, nu)` and the static graph, with the **same formulas as `LoadModel`** (write a small function and test it against `LoadModel` on a few samples):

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

Scaling so that λ_phys is meaningful: divide each node's residual by the diagonal of the reference stiffness (Jacobi), `r_i = R_i / K_ii(U = 0)`, so that `r` is in mm like `U`. `K_ii` from `TorchFEM.elastic_blocks(F = I, ν)` summed onto the nodes (once per lung, cached in `static.pt`). Then `L_phys = mean over free nodes of |r_i|² / σ²`. Start with λ_phys = 0.1, sweep 0.01–1.

Expected: little change where the data are dense; better behaviour outside the sampled loads and on new geometries; smoother, self-consistent fields.

### 7.3 Experiment 3: physics only

`L = L_phys`, no FEM data (the FEM is used only for validation). Harder:

- the Neo-Hookean energy has `log J`: an inverted element (J ≤ 0) or J ≤ φ gives NaN / ∞. In the loss, replace the barrier and the `log J` below a small J by a quadratic extension (a smooth penalty), and report the fraction of tets with J < φ + onset.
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
- `torch` imported at the top of `torch_physics.py` is fine (like `torch_solver.py`): no prediction module imports it (`tests/test_predict.py` checks).

### 8.1 Wall (smooth field, `wall_update: "potential"`)

From `nodal.NodalSolver._field_wall` and `wall_field.py`:

```
x_i = X_i + U_i                       (surface nodes)
g_i = phi(x_i) − allow_i              (phi = tricubic B-spline of the smoothed signed distance grid)
w(g) = k/(2e) · (pos(g)² − pos(g − e)²)      k = physics.wall.stiffness = 20 (E/mm), e = physics.wall.eps = 0.5 mm
f_wall,i = area_i · w(g_i) · ∇phi(x_i)
```

Torch port of `WallField.__call__` (value and gradient; autograd gives the rest): the B-spline coefficients `ndimage.spline_filter(grid, order=3, mode="mirror")` computed once in numpy and stored as a tensor; per point, the 4×4×4 coefficient block around `floor((x − origin)/h)` and the cubic weights of `wall_field._basis`. Points outside the grid: clamp to the border in the loss and add a penalty (the FEM rejects them).

### 8.2 Barrier (`nodal.barrier_terms`)

```
J = det F per tet,  s = pos(φ + onset − J),  d = J − φ
energy density κ s³ / d   (κ = physics.barrier.stiffness = 1, onset = 0.03)
f_barrier = autograd of Σ_t V_t κ s³ / d   with respect to U
```

Autograd of the energy is enough (the FEM's closed-form force is the same derivative). Guard `d ≤ 0` as in 7.3.

### 8.3 Body force

`b_body` = `body · direction · V_t / 4` on the 4 nodes of every tet (`nodal.set_body`), with `body = lam · s_g` and `direction = (e_B − e_A) / L`.

### 8.4 Sign conventions and the acceptance test

The FEM passes `sign · pressure_sign · q` to the core (`forward.run`, `results.state_arrays`). Determine the sign of `fq` for `TorchFEM.pressure_forces` by the test that decides everything: **at the FEM solution of a generated sample, the torch residual on the free nodes must be at the level of the Newton tolerance** (relative to the pressure forces: `‖R_free‖ / ‖f_pressure‖ ≲ 1e-6` in float64), with and without contact, with and without the barrier active, with and without a body force. This is milestone M4.

---

## 9. Training

- **Splits (by lung, never by sample):** train / validation on the public lungs (e.g. 85 / 15 % of the lungs), test = the 16 cohort patients (section 12). Mirror augmentation only within the training split.
- **Sampler:** uniform over lungs first, then over samples of the lung (so that lungs with more converged runs do not dominate); mix old and new buffer shards (e.g. 70 % recent).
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
- **in prediction** (collapse % of each patient → rules → GNN, supine → supine): ASSD against the FEM prediction (`loo_on003`) and against the real lung;
- **GNN inverse** (section 11 A): q0 and E per patient against the FEM fits.

Use the same functions as the FEM for the surface metrics (`eurelaps_lung.fem.results.target_errors`, `eurelaps_lung.fem.geometry.assd`), so that the numbers are comparable with analysis/results.md. Optionally Dice / HD95 on voxelised surfaces with MONAI metrics (section 13), for readers from imaging.

### 12.3 Speed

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
- Each checkpoint, buffer shard and prepared lung records `eurelaps_lung.__version__` (and the git commit when editable); the GNN code refuses to mix shards of different FEM versions unless told to.
- Private GitHub repository: on the server the `git+https` install needs a token or an SSH key (`git+ssh://git@github.com/...`); otherwise clone and install editable.
- A physics experiment that must not enter the main model (e.g. lobes with sliding fissures): a branch of `lung_collapse`, pinned by commit, not a fork.

### 14.2 Environment

- A **new conda env** on the server (`lunggnn`), not `lungfem` (keep the FEM environment stable): Python ≥ 3.11, torch (CUDA build matching the driver: check `nvidia-smi`; MONAI Physio needs CUDA ≥ 12.8 and torch 2.11, only if it is installed), `nvidia-physicsnemo` (pinned; its torch / CUDA requirements decide the torch version), `torch_geometric` (the version PhysicsNeMo asks for), `neuraloperator` (GINO), `monai` (+ `nibabel`, `itk` or `SimpleITK`), `pyarrow` (parquet index), `eurelaps-lung` editable with the server extras (the generator needs the FEM: GetFEM is not needed, the torch core is; Netgen, VTK, pyacvd for `prepare`).
- The generator can also stay in `lungfem` (it only needs `eurelaps_lung`) and write the buffer that the `lunggnn` training reads: the simplest split if the environments conflict.
- Nothing on the Mac outside `lungct` (CLAUDE.md); training on the server.

---

## 15. Repository layout (`eurelaps-gnn`)

```
eurelaps-gnn/
  pyproject.toml                  # depends on eurelaps-lung (git tag) and nvidia-physicsnemo (pinned), torch, torch_geometric; neuraloperator, monai (optional)
  main_prepare.py, main_generate.py, main_train.py, main_evaluate.py, main_infer.py   # --config FILE [--set key=value ...]
  configs/                        # JSON, section 15b
    README.md                     # every key with meaning and range (as configs/README.md of lung_collapse)
    datasets/<dataset>.json
    lungs/<lung_id>.json          # written by main_prepare.py: eurelaps_lung configs, one per lung
    generate.json
    train/exp1_data.json, exp2_data_phys.json, exp3_phys.json, exp4_gino.json, ...
    evaluate.json
  eurelaps_gnn/
    config.py                     # schema (dataclasses) and loader, same conventions as eurelaps_lung/config.py
    prepare/
      export_surfaces.py          # labelmaps -> LPS surfaces (MONAI / SimpleITK + VTK)
      run_pipeline.py             # eurelaps_lung steps ct, geometry, hilum, fem_setup per lung + prepare_report.json
      static_graph.py             # static.pt (section 5.1)
    generate/
      sampling.py                 # section 4.3 (seeded)
      worker.py                   # generate_run (section 4.2), solver cache per lung
      buffer.py                   # shards + index.parquet + failures.parquet
    data/
      features.py                 # section 5.2-5.3 (load features = LoadModel formulas; tested against it)
      dataset.py                  # buffer -> Data(x, edge_attr, edge_index, y, masks); mirror augmentation
      normalisation.py
    models/
      wrapper.py                  # common interface: features in, U out (normalisation, hard clamp); hides PhysicsNeMo's graph type
      mgn.py                      # PhysicsNeMo MeshGraphNet / BiStrideMeshGraphNet (section 6.2)
      mgn_torch.py                # plain torch MeshGraphNet (6.2b) + converter of the PhysicsNeMo weights
      gino.py                     # neuraloperator GINO on the wall_grid signed distance (7.4)
      transolver.py, deeponet.py  # PhysicsNeMo (7.4)
    losses.py                     # data loss; physics loss = eurelaps_lung.fem.torch_physics.CollapseResidual (section 8), Jacobi-scaled
    train.py                      # experiments 1-3 (loss weights from the config)
    evaluate.py                   # section 12 (uses eurelaps_lung.fem.results.target_errors)
    infer.py                      # section 10 (same API as eurelaps_lung.predict.run)
    inverse.py                    # section 11
  tests/
    test_config.py                # unknown keys refused, _ comments, --set overrides, config_used written
    test_features_vs_loadmodel.py
    test_mirror.py
    test_solver_reuse.py
```

(The residual-at-FEM-solution test lives in `lung_collapse`: `tests/test_torch_physics.py`, section 8.)

---

## 15b. Configs (JSON, the conventions of `lung_collapse`)

The user works with config files: every entry point takes `--config FILE` and `--set key=value` overrides, as `main_fit.py` / `main_predict.py`. Same rules as `eurelaps_lung/config.py`:

- JSON; a schema of dataclasses in `eurelaps_gnn/config.py`; **unknown keys raise an error**; keys starting with `_` are comments;
- paths relative to the JSON file;
- `--set section.key=value` (value parsed as JSON, else a string): reuse `eurelaps_lung.config.apply_overrides`;
- every run writes `config_used_<name>.json` (the config with the overrides) next to its outputs, and the `eurelaps_lung` version;
- a new or changed key goes in `config.py`, `configs/README.md` and, if user-visible, `README.md`.

**Per-lung configs are `eurelaps_lung` configs.** `main_prepare.py` writes `configs/lungs/<lung_id>.json` from `eurelaps_lung.predict.default_config()` (the calibrated model) filled with the lung's inputs, `output_dir`, `physics.emphysema`: the same format as the cohort's `configs/<p>.json`, so any lung can also be run by hand with `main_predict.py --config configs/lungs/<lung_id>.json --collapse 50` of `lung_collapse`. The generator only adds `--set` overrides (gravity, E, q0, ν) to them, never edits them.

Examples (keys to be finalised in `configs/README.md`):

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
  "output_dir": "/home/jovyan/Dataset_Lungs/GNN/lungs"
}
```

```json
// configs/generate.json
{
  "lungs": "configs/lungs/*.json",
  "buffer_dir": "/home/jovyan/Dataset_Lungs/GNN/buffer",
  "workers": 4,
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
// configs/train/exp2_data_phys.json
{
  "run_name": "exp2_mgn",
  "buffer_dir": "/home/jovyan/Dataset_Lungs/GNN/buffer",
  "split": {"val_fraction": 0.15, "seed": 0, "test_configs": "<lung_collapse>/configs/*.json"},
  "model": {"type": "physicsnemo_mgn", "hidden": 128, "blocks": 15, "aggregation": "sum"},
  "features": {"version": 1, "mirror": true},
  "loss": {"data": 1.0, "physics": 0.1, "surface_weight": 2.0, "scale_mm": 10.0},
  "optim": {"lr": 1e-4, "lr_final": 1e-6, "batch_graphs": 16, "epochs": 200, "clip": 1.0},
  "device": "cuda",
  "output_dir": "/home/jovyan/Dataset_Lungs/GNN/runs"
}
```

(JSON has no comments: the `// file` lines above only name the file; in the files use `_comment` keys.)

---

## 16. Milestones with acceptance tests

| # | Milestone | Done when |
|---|---|---|
| M0 | Decisions: datasets, emphysema rule, sampling ranges, test protocol, PhysicsNeMo version / environment | written in this file / NEXT.md |
| M0b | `eurelaps_lung` 0.5.0: `fem/torch_physics.py` + `tests/test_torch_physics.py` (in `lung_collapse`), tag `v0.5.0` | **code and tests done 2026-12-11** (Mac env `lungfem`, section 8); release / tag pending |
| M1 | `prepare` on 5 public lungs (10 lungs with both sides) | pipeline passes; `ct` values plausible; node counts ~1000–2000; one solve converges per lung |
| M2 | Generator | a reused solver gives the same U as a fresh one (≤ 1e-8 mm); 1000 runs; failure table; throughput measured |
| M3 | Features | `features.py` q per triangle and body force equal `LoadModel` (`level.q_tri`, `body_direction · body`) to 1e-12 on 50 samples, all positions and both turns; mirror test (mirrored sample = solve of the mirrored problem, ≤ 1e-6 mm on one case) |
| M4 | Physics loss in `eurelaps-gnn` (`losses.py` on `CollapseResidual`) | on buffer samples the physics loss of the FEM's own U is at the M0b level; Jacobi scaling gives residuals in mm |
| M5 | Experiment 1 | validation nodal error and collapse % error reported; decision on multiscale / more blocks |
| M6 | Experiments 2 and 3 | same table; λ_phys sweep |
| M6b | Experiment 4: GINO, Transolver, DeepONet against the MGN | same table + time, memory, learning curve against the number of training lungs |
| M7 | Test on the 16 patients | section 12 tables, against FEM and reality; in analysis/results.md of this repository |
| M8 | Inverse with the GNN (section 11 A, then B) | q0 and E per patient vs `fitE_on003`; leave-one-out vs `loo_on003` |
| M9 | Inference API + Slicer option | `infer.run` with the API of `predict.run`; the chosen model in plain torch (converted weights, same output as PhysicsNeMo to float precision) or exported; timing |

---

## 17. Risks and known limits

- **Few geometries.** The generalisation is limited by the number of lungs, not of loads. Track the error against the number of training lungs (learning curve); mirror augmentation; MONAI Physio's shape model as a possible source.
- **Domain gap** cavity (cohort) vs inflated lung (public): report both.
- **The surrogate inherits the model:** mesh not converged (1–2 mm), one homogeneous body (no fissures), rigid wall, clamp at the hilum only, calibration supine → supine only; the missing load on karl10, karl18, karl23 (NEXT.md "Limitations").
- **Failures bias the data:** the FEM fails near the barrier and at low E against the wall; keep the failure table and check the coverage of the parameter space.
- **Contact and the compression limit are sharp:** the GNN will smooth them; measure the errors there separately; the physics loss (experiment 2) should help.
- **Extrapolation:** outside the trained ranges the GNN gives plausible but wrong shapes; the inference must warn.
- **Versioning:** a model is tied to the `eurelaps_lung` version, the rules file and the mesh settings it was trained with; store them in the checkpoint and check them at load time.
