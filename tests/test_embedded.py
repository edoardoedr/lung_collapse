"""Trees as axial 1D elements on their centrelines (representation "embedded", fem/embedded.py): the
polylines and their resampling, force and tangent of the segments against finite differences on a small
mesh, the config; then on karl04 with the numpy core the solver's tangent with the segments in it against
finite differences of its residual (skipped without the local setup). Short: no solve.

    python tests/test_embedded.py
"""

import tempfile

import numpy as np

import stubs
from eurelaps_lung.config import load_config
from eurelaps_lung.fem import embedded


def _box_mesh(n=3, h=10.0):
    """Tets of a cube [0, n h]^3 (Delaunay of a grid), positively oriented."""
    from scipy.spatial import Delaunay
    g = np.arange(n + 1) * h
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    T = Delaunay(X).simplices.astype(np.int64)
    d = np.einsum("ij,ij->i", X[T[:, 1]] - X[T[:, 0]], np.cross(X[T[:, 2]] - X[T[:, 0]], X[T[:, 3]] - X[T[:, 0]]))
    T[d < 0] = T[d < 0][:, [0, 2, 1, 3]]
    return X, T[np.abs(d) > 1e-9]


def _y_tree():
    """A Y: a stem of 12 mm and two branches of 8 mm, points every 0.5 mm, radius 2 -> 1 mm; the branches as
    their own polylines repeating the bifurcation point (as exported), one segment given twice."""
    s = np.linspace(0, 12, 25)
    stem = np.c_[np.full_like(s, 15.0), np.full_like(s, 15.0), 3.0 + s]
    b = np.linspace(0, 8, 17)[:, None]
    br1 = stem[-1] + b * np.array([0.6, 0.0, 0.8])
    br2 = stem[-1] + b * np.array([-0.6, 0.0, 0.8])
    P = np.concatenate([stem, br1, br2])
    rad = np.r_[np.linspace(2, 1.5, 25), np.linspace(1.5, 1, 17), np.linspace(1.5, 1, 17)]
    o1, o2 = 25, 42
    lines = np.r_[[(i, i + 1) for i in range(24)], [(o1 + i, o1 + i + 1) for i in range(16)],
                  [(o2 + i, o2 + i + 1) for i in range(16)], [(3, 4)]]
    return P, lines, rad


def test_chains_and_resample():
    """The Y is three polylines after merging the repeated bifurcation point and the repeated segment;
    resampling keeps the length (straight pieces) and gives pieces of about segment_mm."""
    P, lines, rad = embedded.merge_points(*_y_tree())
    ch = embedded.chains(lines, len(P))
    assert len(ch) == 3 and sorted(len(c) for c in ch) == [17, 17, 25], [len(c) for c in ch]
    a, b, r = embedded.resample(P, lines, rad, 2.0)
    L = np.linalg.norm(b - a, axis=1)
    assert abs(L.sum() - 28.0) < 1e-9 and np.all(np.abs(L - 2.0) < 0.01), (L.sum(), L)
    assert 1.0 <= r.min() and r.max() <= 2.0
    return "Y: 3 polylines, %d segments, length %.1f mm" % (len(L), L.sum())


def test_terms_vs_fd():
    """Force = gradient of the energy and tangent = its Hessian (central differences), stretched and
    compressed segments; zero force at rest; E_ratio 1 adds nothing."""
    X, T = _box_mesh()
    P, lines, rad = _y_tree()
    seg = embedded.Segments(X, T, {"airways": dict(E_ratio=50.0, points=P, lines=lines, radius=rad)}, 2.0)
    f0, _, e0 = seg.terms(X, False)
    assert np.abs(f0).max() < 1e-9 and e0 < 1e-18
    rng = np.random.default_rng(0)
    x = X + rng.normal(scale=1.5, size=X.shape)
    lam = seg.stretch(x)
    assert lam.min() < 1 < lam.max(), (lam.min(), lam.max())
    f, H, e = seg.terms(x, True)
    v = rng.normal(size=X.shape)
    eps = 1e-6
    ep = seg.terms(x + eps * v, False)[2]
    em = seg.terms(x - eps * v, False)[2]
    err_f = abs((ep - em) / (2 * eps) - (f * v).sum()) / abs((f * v).sum())
    fp, fm = seg.terms(x + eps * v, False)[0], seg.terms(x - eps * v, False)[0]
    Hv = np.zeros_like(x)
    nd = seg.nodes
    np.add.at(Hv, nd, np.einsum("mabij,mbj->mai", H, v[nd]))
    dfd = (fp - fm) / (2 * eps)
    err_H = np.abs(Hv - dfd).max() / np.abs(dfd).max()
    assert err_f < 1e-6 and err_H < 1e-6, (err_f, err_H)
    one = embedded.Segments(X, T, {"airways": dict(E_ratio=1.0, points=P, lines=lines, radius=rad)}, 2.0)
    assert np.abs(one.terms(x, False)[0]).max() == 0.0
    return "%d segments, stretch %.2f-%.2f: force rel %.1e, tangent rel %.1e" % (len(seg), lam.min(), lam.max(), err_f, err_H)


def test_outside_dropped():
    """Segments with an end farther than CLIP_MM outside the mesh are dropped (the mediastinum)."""
    X, T = _box_mesh()
    P = np.array([[15.0, 15.0, 15.0], [15.0, 15.0, 25.0], [15.0, 15.0, 31.0], [15.0, 15.0, 40.0]])
    seg = embedded.Segments(X, T, {"veins": dict(E_ratio=10.0, points=P, lines=[(0, 1), (1, 2), (2, 3)],
                                                  radius=np.ones(4))}, 2.0)
    v = seg.info["veins"]
    # pieces of 25 / 12 mm: ends up to z 31.25 (1.25 mm outside) kept, from 33.3 dropped
    assert abs(v["length_mm"] - 8 * 25 / 12) < 0.1 and abs(v["dropped_mm"] - 4 * 25 / 12) < 0.1, v
    return "kept %.1f mm, dropped %.1f mm" % (v["length_mm"], v["dropped_mm"])


def test_config():
    """representation embedded: the fast setup, the solver option from the centrelines; the tumour, a tree
    without a centreline, E_Pa refused."""
    base = {"patient": "p", "data_dir": ".", "output_dir": "out",
            "inputs": {"inflated": "lung.vtk", "airways": "a.vtk", "veins": "v.vtk",
                       "centrelines": {"airways": "a_cl.vtk", "veins": "v_cl.vtk"}},
            "physics": {"E_Pa": 1000.0, "materials": {"airways": {"E_ratio": 100.0, "nu": 0.45},
                                                      "veins": {"E_ratio": 100.0, "nu": 0.45}}},
            "fem_setup": {"structures": {"representation": "embedded", "segment_mm": 1.5}},
            "solver": {"core": "torch"}}

    def load(**change):
        raw = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
        for k, v in change.items():
            raw[k] = v
        return load_config(raw, base_dir=tempfile.gettempdir())

    c = load()
    assert c.model == "accurate" and c.representation == "embedded" and c.setup_dir.name == "setup"
    assert not c.fem_setup.structures
    o = c.solver_options()
    assert "structure_materials" not in o and o["embedded"]["segment_mm"] == 1.5
    assert {k: (v["E_ratio"], v["file"].endswith("_cl.vtk")) for k, v in o["embedded"]["trees"].items()} == \
        {"airways": (100.0, True), "veins": (100.0, True)}
    bad = [dict(inputs=dict(base["inputs"], centrelines={"airways": "a_cl.vtk"})),           # veins without
           dict(inputs=dict(base["inputs"], tumour="t.vtk"),
                physics=dict(base["physics"], materials=dict(base["physics"]["materials"],
                                                             tumour={"E_ratio": 5.0, "nu": 0.45}))),
           dict(physics=dict(base["physics"], materials={"airways": {"E_Pa": 1e5, "nu": 0.45},
                                                         "veins": {"E_ratio": 100.0, "nu": 0.45}})),
           dict(inputs=dict(base["inputs"], centrelines={"tumour": "t_cl.vtk"}))]
    for kw in bad:
        try:
            load(**kw)
            raise AssertionError("accepted %s" % list(kw))
        except ValueError:
            pass
    return "fast setup, option from the centrelines; missing centreline, tumour, E_Pa refused"


def test_solver_tangent_karl04():
    """karl04 (10 mm, numpy core): the solver's tangent with a tree embedded against central differences of
    its residual along a random direction, at a random displacement (no solve)."""
    from test_wall_potential import problem, solver
    p = problem()
    if p is None:
        return "skipped"
    rng = np.random.default_rng(1)
    c = p.nodes[p.tets].mean(1)
    mid = p.nodes.mean(0)
    i = np.argsort(np.linalg.norm(c - mid, axis=1))[:1][0]
    far = np.argsort(np.linalg.norm(c - c[i], axis=1))[len(c) // 3]
    P = np.linspace(c[i], c[far], 30)
    tree = dict(E_ratio=100.0, points=P, lines=[(k, k + 1) for k in range(29)], radius=np.full(30, 2.0))
    s = solver(p, embedded={"segment_mm": 3.0, "trees": {"airways": tree}})
    s0 = solver(p)
    assert s.nnz >= s0.nnz
    s.nu = s0.nu = 0.3
    q = np.full(s.K, 0.1)
    s._set_q(q)
    s0._set_q(q)
    U = np.zeros(s.ndof)
    U[s.free] = rng.normal(scale=0.3, size=s.nfree)
    R, A = s._assemble_at(U, True)
    R0, _ = s0._assemble_at(U, False)
    seg = s.embedded
    f, _, _ = seg.terms(s.X + U.reshape(-1, 3), False)
    assert np.abs(R - R0 - f.ravel()).max() < 1e-9
    v = np.zeros(s.ndof)
    v[s.free] = rng.normal(size=s.nfree)
    eps = 1e-6
    Rp, _ = s._assemble_at(U + eps * v, False)
    Rm, _ = s._assemble_at(U - eps * v, False)
    dfd = ((Rp - Rm) / (2 * eps))[s.free]
    Av = A @ v[s.free]
    err = np.abs(Av - dfd).max() / np.abs(dfd).max()
    assert err < 1e-5, err
    rep = s.embedded_report(U)["airways"]
    return "%d segments, nnz %d -> %d, tangent rel %.1e, stretch %.2f-%.2f" % (
        len(seg), s0.nnz, s.nnz, err, rep["stretch_min"], rep["stretch_max"])


if __name__ == "__main__":
    stubs.run_tests(globals())
