"""The collapse (forward) and fit steps end to end on karl04 with the numpy test core and numpy
stand-ins for VTK (fakes.py). Skipped without a local copy of the fem_setup output.

    python tests/test_steps.py
"""

import json
import time
import shutil
import tempfile
from pathlib import Path

import numpy as np

import stubs
import fakes  # noqa: F401
import test_wall_potential as W
from eurelaps_lung.fem import fit, forward
from eurelaps_lung.fem.load import LoadModel
from eurelaps_lung.config import load_config

BASE = {
    "patient": "karl04", "data_dir": ".", "inputs": {"inflated": "lung.vtk", "collapsed": "lung_collapsed.vtk"},
    "solver": {"core": "numpy_core:NumpySolver", "wall_update": "potential", "adaptive_steps": True,
               "warm_substeps": True, "newton_maxit": 50, "load_steps": 4, "max_solve_s": 60},
    "fit": {"time_budget_min": 20},
}
_tmp = {}


def config(overrides=(), **top):
    """A config in a temporary output folder that holds karl04's problem.npz (with the wall field)."""
    p = W.problem()
    if p is None:
        return None
    if "dir" not in _tmp:
        _tmp["dir"] = Path(tempfile.mkdtemp(prefix="lung_steps_"))
        (_tmp["dir"] / "out/fem/setup").mkdir(parents=True)
        p.save(_tmp["dir"] / "out/fem/setup/problem.npz")
        shutil.copy(W.SETUP.parent / "setup_summary.json", _tmp["dir"] / "out/fem/setup/setup_summary.json")
    path = _tmp["dir"] / "cfg.json"
    path.write_text(json.dumps({**BASE, "output_dir": "out", **top}))
    return load_config(path, list(overrides))


def summary(cfg):
    return json.loads((cfg.run_dir / "summary.json").read_text())


def test_load_model():
    """Levels: q and its Jacobian pieces, gravity slope, positions (turned while collapsing: body force)."""
    cfg = config(['physics.E_Pa={"fit":true,"init":1700}',
                  'physics.gravity={"reference":"supine","collapse":"left_lateral","turn":"collapsing"}'])
    if cfg is None:
        return "skipped"
    p = W.problem()
    m = LoadModel(cfg.physics, p)
    lv = m.fit_levels(cfg.fit)[0]
    assert lv.names == ["q0", "gravity_slope"], lv.names
    x = np.array([0.4, 0.3])
    q = lv.q_tri(x)
    free = ~p.clamped_tri
    h = -p.reference[p.tris].mean(1)[:, 1]                      # supine: anterior = up
    slope = np.polyfit(h[free], q[free], 1)[0] * np.ptp(h[free])
    assert abs(slope - 0.3) < 1e-9 and abs(np.average(q[free], weights=m.area[free]) - 0.4) < 1e-12
    assert np.allclose(lv.q_solver(x)[lv.labels[free]], q[free]) and abs(lv.body(x) - 0.3) < 1e-15
    # resultant of the load = the weight along the collapse position: gamma V e_B
    tri_n = np.cross(p.reference[p.tris[:, 1]] - p.reference[p.tris[:, 0]], p.reference[p.tris[:, 2]] - p.reference[p.tris[:, 0]]) / 2
    hc = -(p.reference[p.tris].mean(1) @ np.array([0.0, 1.0, 0.0]))
    surf = -(0.3 / m.extent * (hc - hc.mean()))[:, None] * tri_n   # the gravity term on the whole closed surface
    from eurelaps_lung.fem.geometry import signed_volume
    V = signed_volume(p.reference, p.tris)
    total = surf.sum(0) + 0.3 * m.body_direction * V
    gamma = 0.3 / m.extent
    assert np.allclose(total, gamma * V * np.array([1.0, 0.0, 0.0]), rtol=1e-9, atol=1e-9 * gamma * V), total / (gamma * V)
    E = m.E_of_slope(0.3)
    d = m.describe(lv, x)
    assert abs(d["E_Pa"] - E) < 1e-9 and abs(d["p0_Pa"] - 0.4 * E) < 1e-9 and d["gravity"]["body_force"]
    x0 = lv.x0_from(m.start_q_tri(), 0.4, m.area)
    assert np.allclose(x0, [0.3, m.slope_of_E(1700.0)])   # default q0 start 0.3
    return "E of slope 0.3: %.0f Pa; resultant = weight along the collapse position" % E


def gravity_load(p, gravity, E=1000.0):
    """(q per triangle, body magnitude, body direction, model) of a forward level with this physics.gravity."""
    cfg = config(["physics.E_Pa=%r" % E, "physics.gravity=%s" % json.dumps(gravity), 'physics.collapse={"q0":0.4}'])
    m = LoadModel(cfg.physics, p)
    lv = m.forward_level()
    x = np.full(lv.P, 0.4)
    return lv.q_tri(x), lv.body(x), m.body_direction, m


def test_turn():
    """physics.gravity.turn: supine -> supine is the same load in both modes (and without the key); turned
    with the lung inflated (the default) = the collapse position's gradient, no body force, the weight along it."""
    p = W.problem()
    if p is None:
        return "skipped"
    sup = [gravity_load(p, g) for g in ({"reference": "supine", "collapse": "supine"},
                                        {"reference": "supine", "collapse": "supine", "turn": "inflated"},
                                        {"reference": "supine", "collapse": "supine", "turn": "collapsing"}, "supine")]
    for q, body, _, m in sup[1:]:
        assert np.array_equal(q, sup[0][0], equal_nan=True) and body == sup[0][1] == 0.0 and not m.has_body
    for pos, e in (("left_lateral", [1.0, 0.0, 0.0]), ("right_lateral", [-1.0, 0.0, 0.0]), ("prone", [0.0, -1.0, 0.0])):
        q, body, _, m = gravity_load(p, {"reference": "supine", "collapse": pos})
        q2, body2, _, m2 = gravity_load(p, {"reference": pos, "collapse": pos})
        assert np.array_equal(q, q2, equal_nan=True) and not m.has_body and body == body2 == 0.0 and m.extent == m2.extent
        qc, _, dc, mc = gravity_load(p, {"reference": "supine", "collapse": pos, "turn": "collapsing"})
        assert mc.has_body and np.allclose(dc * mc.extent, np.array(e) - [0.0, 1.0, 0.0])
        # resultant of the gravity term on the whole closed surface: the weight along the collapse position
        X = p.reference
        n = np.cross(X[p.tris[:, 1]] - X[p.tris[:, 0]], X[p.tris[:, 2]] - X[p.tris[:, 0]]) / 2
        hc = -(X[p.tris].mean(1) @ np.array(e))
        from eurelaps_lung.fem.geometry import signed_volume
        gamma, V = m.slope_of_E(1000.0) / m.extent, signed_volume(X, p.tris)
        total = -(gamma * (hc - hc.mean()))[:, None] * n
        assert np.allclose(total.sum(0), gamma * V * np.array(e), atol=1e-9 * gamma * V)
    try:
        config(['physics.gravity={"reference":"supine","collapse":"prone","turn":"later"}'])
        raise AssertionError("turn 'later' accepted")
    except ValueError:
        pass
    return "supine identical in both modes; lateral / prone turned inflated = the collapse position's gradient, no body force"


def test_gravity_terms():
    """load.gravity_terms + config.released_direction (shared with the GNN features) = what LoadModel uses,
    and bit for bit the formula LoadModel had inline before the extraction (2026-12-11), for the named
    positions, both turns and an arbitrary direction; the load q = q0 + s_g hn of the level."""
    p = W.problem()
    if p is None:
        return "skipped"
    from eurelaps_lung.config import released_direction
    from eurelaps_lung.fem.geometry import tri_geometry
    from eurelaps_lung.fem.load import gravity_terms
    C, _, area = tri_geometry(p.reference, p.tris)
    free = ~np.asarray(p.clamped_tri, bool)
    cases = [{"reference": "supine", "collapse": "supine"},
             {"reference": "supine", "collapse": "left_lateral"},
             {"reference": "supine", "collapse": "prone", "turn": "collapsing"},
             {"reference": "supine", "collapse": [0.3, 0.9, -0.2], "turn": "collapsing"},
             {"reference": "supine", "collapse": [0.3, 0.9, -0.2], "turn": "inflated"}]
    for g in cases:
        q, body, d, m = gravity_load(p, g)
        ph = m.ph.gravity
        eA = released_direction(ph["reference"], ph["collapse"], ph["turn"])
        hn, L, bd = gravity_terms(C, area, free, eA, ph["collapse"])
        # the formula of LoadModel before the extraction
        a, b = np.array(ph["gradient"]), np.array(ph["collapse"])
        h = -C @ a
        h = h - np.average(h[free], weights=area[free])
        L0 = float(np.ptp(h[free]))
        assert np.array_equal(hn, np.where(free, h / L0, 0.0)) and L == L0 and np.array_equal(bd, (b - a) / L0), g
        assert np.array_equal(hn, m.hn) and L == m.extent and np.array_equal(bd, m.body_direction), g
        s = m.slope_of_E(1000.0)
        assert np.allclose(q[free], 0.4 + s * hn[free], rtol=0, atol=1e-15), g
        assert body == (s if m.has_body else 0.0), g
    return "%d cases: LoadModel = gravity_terms = the former formula, bit for bit" % len(cases)


def test_forward_volume_ratio():
    """Forward run to a given volume ratio, then the same q0 given directly."""
    cfg = config(['physics.collapse={"volume_ratio":0.8}', "run_name=vol80"])
    if cfg is None:
        return "skipped"
    forward.run(cfg)
    s = summary(cfg)
    assert abs(s["volume_ratio"] - 0.8) <= cfg.collapse.volume_tol and s["physics"]["fitted"] == []
    q0 = s["physics"]["q0"]
    cfg2 = config(['physics.collapse={"q0":%r}' % q0, "run_name=q0"])
    forward.run(cfg2)
    s2 = summary(cfg2)
    assert abs(s2["volume_ratio"] - s["volume_ratio"]) < 1e-6
    assert s["assd_mm"] > 0 and s["wall_field_max_penetration_mm"] < 0.5
    return ("volume 80 %% at q0 %.4f in %d solves (p0 %.0f Pa at E %.0f), ASSD vs the real collapsed lung %.2f mm"
            % (q0, s["solves"], s["physics"]["p0_Pa"], s["physics"]["E_Pa"], s["assd_mm"]))


def test_forward_stops_on_timeout():
    """A solve out of solver.max_solve_s stops the volume search at once (no halving of q0)."""
    cfg = config(['physics.collapse={"volume_ratio":0.5}', "run_name=timeout", "solver.max_solve_s=0.001"])
    if cfg is None:
        return "skipped"
    t0 = time.time()
    try:
        forward.run(cfg)
        raise AssertionError("the run must stop on the timeout")
    except RuntimeError as e:
        assert "max_solve_s" in str(e), e
    return "stopped after one solve, %.1f s" % (time.time() - t0)


def test_forward_E_rule():
    """E from the collapse % (physics.E_Pa {"rule": "collapse"}) and the CT density in the summary."""
    cfg = config(['physics.collapse={"volume_ratio":0.8}', 'physics.E_Pa={"rule":"collapse"}',
                  "physics.ct_density=125", "run_name=rule"])
    if cfg is None:
        return "skipped"
    from eurelaps_lung.config import E_RULE_A, E_RULE_B
    E = 10 ** (E_RULE_A + E_RULE_B * 20.0)
    assert abs(cfg.physics.E_Pa.value - E) < 1e-6 * E
    forward.run(cfg)
    ph = summary(cfg)["physics"]
    assert abs(ph["E_Pa"] - E) < 1e-6 * E and abs(ph["E_rule"]["collapse_percent"] - 20.0) < 1e-9
    assert abs(ph["E_Pa_ct"] - E * 125 / cfg.physics.tissue_density) < 1e-6 * E and abs(ph["p0_Pa_ct"] - ph["q0"] * ph["E_Pa_ct"]) < 1e-6
    return "E %.0f Pa at 20 %% collapse; with the CT density 125 kg/m3: E %.0f, p0 %.0f Pa" % (
        E, ph["E_Pa_ct"], ph["p0_Pa_ct"])


def test_find_q0_near_compression_limit():
    """Volume search on a curve that flattens towards the compression limit (patient_2 with the
    barrier: 0.144 reached in 15 solves against 0.137 with the secant from the origin)."""
    from types import SimpleNamespace
    fc = SimpleNamespace(volume_tol=0.005, max_search_solves=15)
    lim, out = 0.125, []                    # through patient_2's last solves: q0 0.895 -> 0.148, 1.0 -> 0.144
    for target in (0.137, 0.30, 0.60):
        n = [0]

        def solve(q):
            n[0] += 1
            return np.zeros(1), lim + (1.0 - lim) / (1.0 + q / 0.173) ** 2

        q, _, rec = forward.find_q0(solve, target, 0.3, fc)
        assert abs(rec["reached"] - target) <= fc.volume_tol, rec
        out.append("%.3f in %d" % (target, n[0]))
    return "ratio " + ", ".join(out) + " solves"


def test_find_q0_stops_failing_from_rest():
    """Failures before any converged solve stop the search after forward.FAILS_FROM_REST solves (patient_2 at
    E 118 Pa, 2026-12-12: 13 halvings, 1 h 47); a failure after a converged solve still halves the step."""
    from types import SimpleNamespace
    fc = SimpleNamespace(volume_tol=0.005, max_search_solves=15)
    n = [0]

    def never(q):
        n[0] += 1
        return None, None
    try:
        forward.find_q0(never, 0.5, 0.3, fc, slope=3.81)
        raise AssertionError("no error")
    except RuntimeError as e:
        assert n[0] == forward.FAILS_FROM_REST and "3.81" in str(e), (n[0], e)
    calls = []

    def first_fails(q):                       # the first guess fails, the smaller ones converge
        calls.append(q)
        return (None, None) if len(calls) == 1 else (np.zeros(1), 1.0 - q / 1.75)
    q, _, rec = forward.find_q0(first_fails, 0.5, 0.3, fc)
    assert abs(rec["reached"] - 0.5) <= fc.volume_tol, rec
    return "stopped after %d failed solves; first guess failed, then %.3f in %d solves" % (n[0], rec["reached"], len(calls))


def test_find_q0_continuation_in_E():
    """Every solve from rest fails at a large gravity slope (patient_2, fraction 100x, slope 3.60, 2026-12-13):
    the search is continued in E (forward.find_q0_by_continuation) and reaches the target at the given slope;
    at a slope that fails also at E x 16 it stops with FailedFromRest."""
    from types import SimpleNamespace
    fc = SimpleNamespace(volume_tol=0.005, max_search_solves=15)

    def make(slope, rest_max=1.2, warm_jump=1.0):
        last = [None]                                           # the slope of the last converged state
        calls = []

        def solve(q, s=None):
            s = slope if s is None else s
            calls.append((q, s))
            ok = s <= rest_max if last[0] is None else s - last[0] <= warm_jump
            if not ok:
                return None, None
            last[0] = s
            return np.zeros(1), 1.0 - q / 1.75 - 0.05 * s
        return solve, calls

    solve, calls = make(3.6)
    try:
        forward.find_q0(solve, 0.5, 0.3, fc, 3.6)
        raise AssertionError("no error from rest")
    except forward.FailedFromRest:
        pass
    q, _, rec = forward.find_q0_by_continuation(solve, 0.5, 0.3, fc, 3.6)
    assert abs(rec["reached"] - 0.5) <= fc.volume_tol and calls[-1][1] == 3.6, (rec, calls[-1])
    assert abs(q - 1.75 * (0.5 - 0.05 * 3.6)) < 0.02, q
    c = rec["continuation"]
    assert c["E_factor"] == 4.0 and c["slope_ramp"][-1][0] == 3.6, c
    solve, _ = make(30.0)
    try:
        forward.find_q0_by_continuation(solve, 0.5, 0.3, fc, 30.0)
        raise AssertionError("no error at slope 30")
    except forward.FailedFromRest as e:
        assert "x 16" in str(e), e
    return "slope 3.6 from E x %g, ramp %s, q0 %.3f in %d solves" % (
        c["E_factor"], [round(r[0], 2) for r in c["slope_ramp"]], q, len(calls))


def test_fit_recovers_parameters():
    """Synthetic target = a forward run; the fit of q0 and E must find the parameters back.
    E 960 / start 2000 at density 200 = the slopes of E 1200 / 2500 at 250 (the test before 2026-11-17)."""
    cfg = config(['physics.collapse={"q0":0.35}', "physics.E_Pa=960", "run_name=truth"])
    if cfg is None:
        return "skipped"
    forward.run(cfg)
    truth = np.load(cfg.run_dir / "state.npz")["surface_displacement"]
    import dataclasses
    p = W.problem()
    synth = dataclasses.replace(p, target_points=p.reference + truth, target_tris=p.tris.copy())
    synth.save(cfg.setup_dir / "problem.npz")
    try:
        cfg = config(['physics.collapse={"q0":{"fit":true,"init":0.5}}', 'physics.E_Pa={"fit":true,"init":2000}',
                      "run_name=refit", "fit.target_error_mm=0.001"])
        fit.run(cfg)
        s = summary(cfg)
    finally:
        p.save(cfg.setup_dir / "problem.npz")
    ph = s["physics"]
    assert abs(ph["q0"] - 0.35) < 2e-3 and abs(ph["E_Pa"] - 960) < 12, ph
    assert s["assd_mm"] < 0.05 and set(ph["fitted"]) == {"q0", "gravity_slope"}
    return "q0 %.4f (0.35), E %.0f Pa (960), ASSD %.4f mm, %d solves (%d failed)" % (
        ph["q0"], ph["E_Pa"], s["assd_mm"], s["evals"], s["failed_solves"])


def test_fit_real_target():
    """Fit of q0 on the real collapsed lung, default physics (gravity supine, E 1.36 kPa, density 200)."""
    cfg = config(["run_name=real"])
    if cfg is None:
        return "skipped"
    fit.run(cfg)
    s = summary(cfg)
    assert s["physics"]["fitted"] == ["q0"] and s["failed_solves"] == 0 and s["assd_mm"] < s["baseline_assd_mm"]
    return "ASSD %.2f mm (no deformation %.2f), p0 %.0f Pa, collapse %.0f %%, %d solves" % (
        s["assd_mm"], s["baseline_assd_mm"], s["physics"]["p0_Pa"], s["collapse_percent"], s["evals"])


def test_fit_start_by_volume():
    """A fit whose first solve fails (patient_2 at E 286 Pa from rest, 2026-12-11) starts again from the volume search
    (fit.start_by_volume, forward.find_q0) and reaches the fit that did not fail."""
    cfg = config(["run_name=start_ok"])
    if cfg is None:
        return "skipped"
    fit.run(cfg)
    ok = summary(cfg)
    make = fit.make_solver

    def failing(*a, **k):                     # the second solve (the fit's first, after the sign check) fails
        s = make(*a, **k)
        solve, n = s.solve, [0]

        def solve_once_failing(*args):
            n[0] += 1
            return None if n[0] == 2 else solve(*args)
        s.solve = solve_once_failing
        return s
    fit.make_solver = failing
    try:
        cfg = config(["run_name=start_fail"])
        fit.run(cfg)
    finally:
        fit.make_solver = make
    s = summary(cfg)
    st = s["start_search"]
    assert ok["start_search"] is None and st is not None and s["failed_solves"] == 1, (st, s["failed_solves"])
    assert abs(st["reached"] - s["target_volume_ratio"]) <= cfg.collapse.volume_tol, st
    # the same minimum within the level plateau stop (fit.level_min_improve 0.005: the restarted level stops there,
    # 2026-12-11: loss 12.515 vs 12.504 mm, q0 0.3896 vs 0.3851)
    l0, l1 = ok["levels"][-1]["best_err_mm"], s["levels"][-1]["best_err_mm"]
    assert abs(l1 - l0) < 2 * cfg.fit.level_min_improve * l0 and abs(s["physics"]["q0"] - ok["physics"]["q0"]) < 0.01, (
        l1, l0, s["physics"]["q0"], ok["physics"]["q0"])
    return ("start q0 %.4f (volume %.3f) in %d solves; fit q0 %.4f vs %.4f without the failure, loss %.3f vs %.3f mm, "
            "ASSD %.3f vs %.3f mm" % (st["q0"], st["reached"], len(st["history"]), s["physics"]["q0"], ok["physics"]["q0"],
                                     l1, l0, s["assd_mm"], ok["assd_mm"]))


def sphere(center, radius, n=200, seed=0):
    """(points, triangles) of a closed, outward-oriented sphere."""
    from scipy.spatial import ConvexHull
    dirs = np.random.default_rng(seed).normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    tris = ConvexHull(dirs).simplices
    nrm = np.cross(dirs[tris[:, 1]] - dirs[tris[:, 0]], dirs[tris[:, 2]] - dirs[tris[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, dirs[tris].mean(1)) < 0
    tris[flip] = tris[flip][:, ::-1]
    return np.asarray(center) + radius * dirs, tris


def test_materials():
    """physics.materials: the parenchyma's keys, every structure with the parenchyma's material by default;
    a material of its own needs E_Pa and nu (0.5.0); the old physics.material and unknown structures refused."""
    cfg = config(['physics.materials={"parenchyma":{"name":"neo_hookean","nu":0.35}}'])
    if cfg is None:
        return "skipped"
    ph = cfg.physics
    from eurelaps_lung.config import STRUCTURES
    assert ph.material == "neo_hookean" and ph.nu.value == 0.35 and ph.materials == {k: "parenchyma" for k in STRUCTURES}
    own = config(['physics.materials={"tumour":{"E_Pa":5000,"nu":0.45}}']).physics.materials["tumour"]
    assert own == {"name": "neo_hookean", "E_Pa": 5000.0, "nu": 0.45, "params": {}}
    for bad in ('physics.material={"nu":0.3}', 'physics.materials={"tumour":{"name":"neo_hookean","nu":0.45}}',
                'physics.materials={"vessels":"parenchyma"}'):
        try:
            config([bad])
            raise AssertionError("accepted: " + bad)
        except ValueError:
            pass
    return "parenchyma nu 0.35, structures = parenchyma; own material read; old key, no E_Pa, unknown structure refused"


def test_tumour_in_run():
    """A forward run with inputs.tumour (fem/structures.py): the mechanics unchanged, the tumour in the summary
    and per frame, its last frame = the run's result."""
    p = W.problem()
    if p is None:
        return "skipped"
    from eurelaps_lung import data_io, vtk_mesh
    from eurelaps_lung.fem.tumour import closest_point_on_triangles
    cent = p.nodes[p.tets].mean(1)
    d, _, _ = closest_point_on_triangles(cent, p.reference, p.tris)
    P, T = sphere(cent[d.argmax()], 8.0)
    read = data_io.read_surface
    data_io.read_surface = lambda path, space: vtk_mesh.Surface(P, T) if str(path).endswith("tumour.vtk") \
        else read(path, space)
    try:
        base = ['physics.collapse={"q0":0.3}', "collapse.sequence_frames=2"]
        cfg0 = config(base + ["run_name=no_tumour"])
        forward.run(cfg0)
        cfg = config(base + ["run_name=tumour", "inputs.tumour=tumour.vtk"])
        forward.run(cfg)
    finally:
        data_io.read_surface = read
    s0, s = summary(cfg0), summary(cfg)
    assert "tumour" not in s0 and s["volume_ratio"] == s0["volume_ratio"]
    t = s["tumour"]
    assert t["material"] == "parenchyma" and t["frames"] == 3 and t["path_length_mm"] >= t["collapsed"]["displacement_norm_mm"] - 1e-6
    rows = (cfg.run_dir / "sequence" / "tumour_track.csv").read_text().splitlines()
    last = dict(zip(rows[0].split(","), map(float, rows[-1].split(","))))
    assert len(rows) == 4 and abs(last["disp_mm"] - t["collapsed"]["displacement_norm_mm"]) < 1e-3
    return ("same collapse with and without it; centroid moved %.1f mm, depth %.1f -> %.1f mm, path %.1f mm"
            % (t["collapsed"]["displacement_norm_mm"], t["inflated"]["depth_mm"], t["collapsed"]["depth_mm"],
               t["path_length_mm"]))


def test_tumour():
    """fem/tumour.py: tied by barycentric coordinates, a linear displacement field is carried exactly
    (P1); the centroid follows; a tumour outside the lung is refused."""
    p = W.problem()
    if p is None:
        return "skipped"
    from eurelaps_lung.fem.tumour import TumourTracker, closest_point_on_triangles
    cent = p.nodes[p.tets].mean(1)
    d, _, _ = closest_point_on_triangles(cent, p.reference, p.tris)
    c0 = cent[d.argmax()]
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(200, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    from scipy.spatial import ConvexHull
    tris = ConvexHull(dirs).simplices
    n = np.cross(dirs[tris[:, 1]] - dirs[tris[:, 0]], dirs[tris[:, 2]] - dirs[tris[:, 0]])
    flip = np.einsum("ij,ij->i", n, dirs[tris].mean(1)) < 0          # outward, consistent
    tris[flip] = tris[flip][:, ::-1]
    trk = TumourTracker(p, c0 + 8.0 * dirs, tris)
    assert np.linalg.norm(trk.c_ref - c0) < 0.5 and not trk.outside.any()
    A = rng.normal(scale=0.05, size=(3, 3))
    b = np.array([3.0, -2.0, 1.0])
    U = p.nodes @ A.T + b
    pts, m = trk.measure(U)
    assert np.allclose(pts, trk.X + trk.X @ A.T + b, atol=1e-9)
    assert np.allclose(m["centroid_mm"], trk.c_ref + A @ trk.c_ref + b, atol=1e-9)
    assert abs(m["displacement_norm_mm"] - np.linalg.norm(A @ trk.c_ref + b)) < 1e-9
    far = p.reference.max(0) + 50.0
    try:
        TumourTracker(p, far + 5.0 * dirs, tris)
        raise AssertionError("a tumour outside the lung was accepted")
    except ValueError:
        pass
    return "linear field carried exactly; centroid %.1f mm deep; outside tumour refused" % d.max()


if __name__ == "__main__":
    stubs.run_tests(globals())
