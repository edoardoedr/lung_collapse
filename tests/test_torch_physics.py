"""fem/torch_physics.py (the residual of the FEM in torch, for physics losses) against the torch core's
own residual (NodalSolver._assemble_at: material, pressure, barrier, body force, smooth-field wall),
on karl04 of campaign v3 (real wall field) at fitted / forward states and around them; its
derivative against the core's tangent; the torch B-spline against wall_field.WallField; the barrier
against nodal.barrier_terms. Needs the real torch (Mac: conda env lungfem); skipped with the stubs
or without the local setup (results/FEM_v3/karl04).

    /opt/miniconda3/envs/lungfem/bin/python tests/test_torch_physics.py
"""

import json
from unittest.mock import MagicMock

import numpy as np

import stubs
import torch
from eurelaps_lung.fem.problem import CollapseProblem

CASE = stubs.ROOT / "results/FEM_v3/karl04"
RUNS = ("fitE_on003", "c3_supine_E700", "c3_left_lateral_E1200")     # barrier inactive / strongly active
_cache = {}


def _skip():
    return isinstance(torch, MagicMock) or not (CASE / "fem/setup/problem.npz").is_file()


def _problem():
    if "p" not in _cache:
        _cache["p"] = CollapseProblem.load(CASE / "fem/setup/problem.npz")
    return _cache["p"]


def _run(name):
    with np.load(CASE / "runs" / name / "state.npz") as b:
        st = {k: b[k] for k in b.files}
    summary = json.loads((CASE / "runs" / name / "summary.json").read_text())
    return st, summary


def _options(summary):
    b = summary["physics"]["barrier"]
    return dict(wall_update="potential", wall_stiffness=20.0, wall_eps=0.5, device="cpu", dtype="float64",
                linear_solver="scipy", device_tangent=False,
                barrier=None if b is None else dict(phi=b["phi"], stiffness=b["stiffness"], onset=b["onset"]))


def _pair(name, body=0.0, body_direction=None):
    """(core, CollapseResidual, U (n, 3), load args) for a run's state; the core holds the run's load."""
    from eurelaps_lung.fem.solvers.torch_solver import TorchSolver
    from eurelaps_lung.fem.torch_physics import CollapseResidual
    p = _problem()
    st, summary = _run(name)
    o = _options(summary)
    core = TorchSolver(p, o)
    q, labels, sign, nu = st["q"], st["tri_labels"], float(st["pressure_sign"]), float(st["nu"])
    core.set_regions(labels, len(q))
    core._set_q(sign * q)
    core.nu = nu
    if body_direction is not None:
        core.set_body(body_direction)
    core.body = body
    res = CollapseResidual(p, o, sign=sign)
    q_tri = np.where(labels >= 0, q[np.maximum(labels, 0)], np.nan)
    U = st["solver_state"].reshape(-1, 3)
    return core, res, U, (q_tri, nu, body, body_direction)


def _compare(core, res, U, args):
    R_core = core._assemble_at(U.ravel(), False)[0].reshape(-1, 3)
    R = res.residual(torch.as_tensor(U), *args).numpy()
    scale = np.abs(R_core).max()
    return np.abs(R - R_core).max() / scale, R, R_core


def test_residual_equals_core():
    if _skip():
        return "skipped"
    out = []
    for name in RUNS:
        core, res, U, args = _pair(name)
        diag = res.diagnostics(torch.as_tensor(U))
        rel, R, _ = _compare(core, res, U, args)
        assert rel < 1e-12, (name, rel)
        # at the FEM solution the free residual is at the Newton tolerance
        f_p = res.parts(torch.as_tensor(U), *args)["pressure"].numpy()
        free = res.free.numpy()
        eq = np.abs(R[free]).max() / np.abs(f_p[free]).max()
        assert eq < 1e-5, (name, eq)
        out.append("%s: vs core %.0e, equilibrium %.0e, %d tets in the barrier" % (name, rel, eq, diag["tets_in_barrier"]))
    return "; ".join(out)


def test_float32():
    """float32 (the GNN's training dtype) against float64 at the FEM states, every term (the wall field in
    float32 once read centred coordinates against its absolute origin: wall forces 1e6 off)."""
    if _skip():
        return "skipped"
    from eurelaps_lung.fem.torch_physics import CollapseResidual
    out = []
    for name in RUNS:
        _, res, U, args = _pair(name)
        res32 = CollapseResidual(_problem(), res.options, sign=1.0, dtype="float32")
        P64 = res.parts(torch.as_tensor(U), *args)
        P32 = res32.parts(torch.as_tensor(U, dtype=torch.float32), *args)
        scale = float(P64["pressure"].abs().max())
        err = {k: float((P32[k].double() - P64[k]).abs().max()) / scale for k in P64}
        # the wall (k / eps) and the barrier (1 / (J - phi)) are steep: their float32 rounding is amplified
        assert all(e < (1e-3 if k in ("wall", "barrier") else 1e-5) for k, e in err.items()), (name, err)
        d32, d64 = res32.diagnostics(torch.as_tensor(U, dtype=torch.float32)), res.diagnostics(torch.as_tensor(U))
        assert d32.get("points_out_of_grid") == d64.get("points_out_of_grid") == 0, (d32, d64)
        out.append("%s wall %.0e, barrier %.0e, others %.0e" % (name, err["wall"], err["barrier"], max(
            v for k, v in err.items() if k not in ("wall", "barrier"))))
    return "term error / max pressure force: " + ", ".join(out)


def test_residual_away_from_equilibrium():
    if _skip():
        return "skipped"
    out = []
    for name in RUNS[1:]:
        core, res, U, args = _pair(name)
        # the displacement scaled: out of equilibrium. Only the admissible states are compared (the core
        # rejects J <= phi). J is not monotonic in the scale (rotations): from x0.7 to x0.95 of the
        # c3 states some tets fall below phi (and with noise of 0.005 mm on the equilibrium), so the
        # admissible ones here have the barrier off; the active barrier is checked by
        # test_residual_equals_core (thousands of active tets), test_barrier_vs_numpy, test_derivative_*
        done = []
        for s in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
            V = s * U
            diag = res.diagnostics(torch.as_tensor(V))
            if diag["tets_below_phi"] or diag["points_out_of_grid"]:
                continue
            rel, R, _ = _compare(core, res, V, args)
            assert rel < 1e-12, (name, s, rel)
            done.append((s, rel, diag["tets_in_barrier"]))
        assert done, name
        out.append("%s: %s" % (name, ", ".join("x%.2f %.0e (%d in the barrier)" % d for d in done)))
    return "; ".join(out)


def test_body_force():
    if _skip():
        return "skipped"
    d = np.array([1.0, -1.0, 0.0]) / 150.0                     # (e_B - e_A) / L, supine -> left lateral, L 150 mm
    core, res, U, args = _pair("c3_left_lateral_E1200", body=0.3, body_direction=d)
    rel, _, _ = _compare(core, res, U, args)
    assert rel < 1e-12, rel
    total = res.body_forces(d, 0.3).sum(0).numpy()
    vol = float(res.vol_node.sum())
    assert np.allclose(total, 0.3 * d * vol), (total, vol)
    return "vs core %.0e; resultant = body x direction x volume (%.0f mL)" % (rel, vol / 1000)


def test_derivative_equals_tangent():
    """d R / d U by autograd (jvp) along random free directions against the core's tangent."""
    if _skip():
        return "skipped"
    from torch.func import jvp
    core, res, U, args = _pair("c3_supine_E700")               # barrier active and wall in contact
    _, A = core._assemble_at(U.ravel(), True)
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(3):
        v = np.zeros(core.ndof)
        v[core.free] = rng.normal(size=core.nfree)
        _, dR = jvp(lambda u: res.residual(u, *args), (torch.as_tensor(U),), (torch.as_tensor(v.reshape(-1, 3)),))
        Av = A @ v[core.free]
        worst = max(worst, np.abs(dR.numpy().ravel()[core.free] - Av).max() / np.abs(Av).max())
    assert worst < 1e-10, worst
    return "jvp vs tangent rel %.0e" % worst


def test_wall_field_port():
    if _skip():
        return "skipped"
    from eurelaps_lung.fem.torch_physics import TorchWallField
    p = _problem()
    W, T = p.wall_field(), TorchWallField.from_problem(p)
    rng = np.random.default_rng(2)
    x = p.reference + rng.normal(0.0, 3.0, p.reference.shape)
    x = x[W.inside(x)]
    phi, g = W(x, derivatives=1)
    tphi, tg = T(torch.as_tensor(x))
    e_phi, e_g = np.abs(tphi.numpy() - phi).max(), np.abs(tg.numpy() - g).max()
    assert e_phi < 1e-10 and e_g < 1e-10, (e_phi, e_g)
    assert bool(T.inside(torch.as_tensor(x)).all())
    return "%d points: phi %.0e mm, gradient %.0e" % (len(x), e_phi, e_g)


def test_wall_field_out_of_grid():
    """Points beyond the grid take the field at its border, in float64 and float32 (in float32 the clamp of t
    rounded to the last cell's end and the stencil left the grid: found by the GNN's physics loss)."""
    if _skip():
        return "skipped"
    from eurelaps_lung.fem.torch_physics import TorchWallField
    p = _problem()
    far = np.array([p.wall_origin + 1e4, p.wall_origin - 1e4, p.wall_origin + np.array(p.wall_grid.shape) *
                    float(p.wall_spacing)])
    for dt in (torch.float64, torch.float32):
        T = TorchWallField.from_problem(p, dtype=dt)
        phi, g = T(torch.as_tensor(far, dtype=dt))
        assert bool(torch.isfinite(phi).all() and torch.isfinite(g).all()), dt
        assert not bool(T.inside(torch.as_tensor(far, dtype=dt)).any())
    return "finite at the border in float64 and float32"


def test_barrier_vs_numpy():
    """Uniform compression to J = phi + onset / 2 (every tet active) against nodal.barrier_terms."""
    if _skip():
        return "skipped"
    from eurelaps_lung.fem.solvers.nodal import barrier_terms
    _, res, _, _ = _pair("fitE_on003")
    phi, kappa, onset = res.barrier
    X = res.fem.X.numpy()
    c = (phi + 0.5 * onset) ** (1.0 / 3.0)
    U = (c - 1.0) * (X - X.mean(0))
    fe = res.fem
    F, J = fe.deformation_gradient(torch.as_tensor(U))
    f = res.barrier_forces(torch.as_tensor(U), F, J).numpy()
    _, _, f_np, _ = barrier_terms(F.numpy(), fe.G.numpy(), fe.V.numpy(), phi, kappa, onset, False)
    ref = np.zeros_like(U)
    np.add.at(ref, fe.T.numpy().ravel(), f_np.reshape(-1, 3))
    rel = np.abs(f - ref).max() / np.abs(ref).max()
    assert rel < 1e-12, rel
    return "all %d tets active: vs barrier_terms %.0e" % (len(J), rel)


def test_jacobi_scale():
    if _skip():
        return "skipped"
    _, res, U, args = _pair("c3_supine_E700")
    k = res.jacobi_scale(args[1])
    assert bool((k > 0).all())
    p = res.parts(torch.as_tensor(U), *args)["pressure"]
    loaded = res.free & (p.abs().sum(1) > 0)                   # free surface nodes
    r = (p / k)[loaded].norm(dim=1)
    return "K_ii %.2g .. %.2g; |pressure| / K_ii on the loaded nodes median %.2f mm" % (
        float(k.min()), float(k.max()), float(r.median()))


def test_from_config():
    """The physics of a PipelineConfig (configs/karl04.json, v3 folder) = the options of the core."""
    if _skip():
        return "skipped"
    from eurelaps_lung.config import load_config
    from eurelaps_lung.fem.torch_physics import CollapseResidual
    cfg = load_config(stubs.ROOT / "configs/karl04.json", ["output_dir=%s" % CASE, "data_dir=%s" % (stubs.ROOT / "Input_Data/karl04")])
    res = CollapseResidual.from_config(cfg, _problem())
    o = cfg.solver_options()
    assert res.barrier == (o["barrier"]["phi"], o["barrier"]["stiffness"], o["barrier"]["onset"])
    assert (res.wall_k, res.wall_e) == (o["wall_stiffness"], o["wall_eps"])
    return "barrier %s, wall %g / %g" % (tuple(round(v, 3) for v in res.barrier), res.wall_k, res.wall_e)


def test_tet_scale_given():
    """tet_scale (the factors computed once, given by a caller whose mesh is not where the trees are: eurelaps_gnn's
    mirror) = structure_fraction computed from the trees' surfaces; a wrong length is refused."""
    if _skip() or not (stubs.ROOT / "Input_Data/karl04/lung_airways.vtk").is_file():
        return "skipped"
    from eurelaps_lung.fem.structure_grid import fraction_scale
    from eurelaps_lung.fem.torch_physics import CollapseResidual
    _, res, U, args = _pair(RUNS[1])
    trees = {t: dict(file=str(stubs.ROOT / "Input_Data/karl04" / ("lung_%s.vtk" % t)), E_ratio=100.0)
             for t in ("airways", "arteries", "veins")}
    o = dict(res.options, structure_fraction=dict(voxel_mm=0.75, structures=trees))
    a = CollapseResidual(_problem(), o, sign=res.sign)
    scale = fraction_scale(_problem(), o["structure_fraction"])[0]
    b = CollapseResidual(_problem(), res.options, sign=res.sign, tet_scale=scale)
    Ra, Rb, R1 = (r.residual(torch.as_tensor(U), *args) for r in (a, b, res))
    assert torch.equal(Ra, Rb)
    assert float((Ra - R1).abs().max()) > 1e-3 * float(R1.abs().max())      # the trees change the residual
    try:
        CollapseResidual(_problem(), res.options, tet_scale=scale[:-1])
        raise AssertionError("tet_scale of the wrong length accepted")
    except ValueError:
        pass
    return "given = computed; %d of %d tets stiffened (max x%.0f)" % (int((scale > 1).sum()), len(scale), scale.max())


if __name__ == "__main__":
    stubs.run_tests(globals())
