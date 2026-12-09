"""Model "accurate": the airway and vessel trees inside the lung (config, fem/trees.py, the torch core's
material per tetrahedron). The config part runs anywhere; the trees' grid needs VTK, the material groups
torch (skipped without them).

    python tests/test_trees.py
"""

import importlib.util
import tempfile

import numpy as np

import stubs
from eurelaps_lung.config import TREES, load_config



def _real(name):
    """True when the library itself is installed (not stubs.py's stand-in)."""
    spec = importlib.util.find_spec(name)
    return spec is not None and not isinstance(spec.loader, stubs._Finder)


REAL_VTK, TORCH = _real("vtkmodules"), _real("torch")

BASE = {"patient": "p", "data_dir": ".", "output_dir": "out", "inputs": {"inflated": "lung.vtk"},
        "physics": {"E_Pa": 1000.0}}
TREE_INPUTS = {"airways": "a.vtk", "arteries": "b.vtk", "veins": "c.vtk"}
MATS = {"airways": {"E_Pa": 50000.0, "nu": 0.45}, "arteries": {"E_Pa": 10000.0, "nu": 0.4},
        "veins": {"E_Pa": 8000.0, "nu": 0.4}}


def cfg(model=None, trees=None, mats=None, E=1000.0):
    raw = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}
    raw["physics"] = {"E_Pa": E, "materials": dict(mats or {})}
    if model:
        raw["model"] = model
    if trees:
        raw["inputs"] = dict(raw["inputs"], trees=trees)
    return load_config(raw, base_dir=tempfile.gettempdir())


def test_config():
    """fast is the default and ignores the trees; accurate needs the trees and their materials, has its own
    setup folder, and gives the core each tree's stiffness relative to the parenchyma."""
    fast = cfg()
    assert fast.model == "fast" and fast.setup_dir.name == "setup" and fast.fem_setup.trees is None
    fast_t = cfg(trees=TREE_INPUTS, mats=MATS)                 # trees given, model fast: not used
    assert fast_t.setup_dir.name == "setup" and fast_t.fem_setup.trees is None
    acc = cfg("accurate", TREE_INPUTS, MATS)
    assert acc.setup_dir.name == "setup_accurate" and set(acc.fem_setup.trees) == set(TREES)
    try:
        o = acc.solver_options()
    except ImportError:
        o = None                                              # the torch core cannot be imported here
    if o is not None:
        tm = o["tree_materials"]
        assert {k: (v["E_ratio"], v["nu"]) for k, v in tm.items()} == {1: (50.0, 0.45), 2: (10.0, 0.4), 3: (8.0, 0.4)}
    for kw in (dict(model="accurate"),                                    # no trees
               dict(model="accurate", trees=TREE_INPUTS),                 # no materials
               dict(model="accurate", trees={"arteries": "b.vtk"}, mats={"arteries": {"E_Pa": 1e4}}),   # no nu
               dict(model="exact")):
        try:
            cfg(**kw)
            raise AssertionError("accepted %s" % kw)
        except ValueError:
            pass
    try:
        cfg("accurate", TREE_INPUTS, MATS, E={"fit": True, "init": 1000.0, "bounds": [100, 10000]}).solver_options()
        raise AssertionError("accurate with E fitted accepted")
    except (NotImplementedError, ImportError):
        pass
    return "fast default (trees ignored); accurate: setup_accurate, ratios 50/10/8; missing trees, materials, nu refused"


def test_tree_grid():
    """A straight tube of radius 5 mm in a ball: radius found, size limited along it, tets tagged by centroid."""
    if not REAL_VTK:
        return "skipped (no VTK)"
    from vtkmodules.vtkFiltersSources import vtkCylinderSource, vtkSphereSource
    from vtkmodules.vtkFiltersCore import vtkTriangleFilter
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from eurelaps_lung.fem.trees import TreeGrid

    def tri(src):
        t = vtkTriangleFilter()
        t.SetInputConnection(src.GetOutputPort())
        t.Update()
        pd = t.GetOutput()
        return vtk_to_numpy(pd.GetPoints().GetData()).astype(float), vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    sph = vtkSphereSource()
    sph.SetRadius(60.0)
    sph.SetThetaResolution(48)
    sph.SetPhiResolution(48)
    cyl = vtkCylinderSource()
    cyl.SetRadius(5.0)
    cyl.SetHeight(80.0)
    cyl.SetResolution(48)
    cyl.CappingOn()
    g = TreeGrid(tri(sph), {"arteries": tri(cyl)}, voxel_mm=0.5)
    P, r = g.medial["arteries"]
    assert len(P) and abs(np.median(r) - 5.0) < 0.6, np.median(r)
    lh = g.local_h(1.5, 2.0, 8.0)
    assert len(lh) and np.allclose(lh[:, 3], 7.5, atol=0.9), np.unique(lh[:, 3].round(1))
    assert list(g.labels_at(np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 39.0, 0.0], [0.0, 45.0, 0.0]]))) == [2, 0, 2, 0]
    return "radius %.2f mm (true 5), h %.1f mm at %d points, labels by voxel" % (np.median(r), np.median(lh[:, 3]), len(lh))


def _cube_mesh(n=3):
    """A cube of n^3 cells, 6 tets each (positively oriented)."""
    g = np.stack(np.meshgrid(*[np.arange(n + 1)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float) * 10.0
    idx = lambda i, j, k: (i * (n + 1) + j) * (n + 1) + k
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                v = [idx(i + a, j + b, k + c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
                for t in ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)):
                    q = [v[m] for m in t]
                    a, b, c, d = g[q]
                    if np.dot(b - a, np.cross(c - a, d - a)) < 0:
                        q[1], q[2] = q[2], q[1]
                    tets.append(q)
    return g, np.array(tets)


def test_material_groups():
    """TorchFEM groups: parenchyma everywhere = the single material; a group E_ratio times stiffer gives
    E_ratio times its forces and tangent; a group's own nu is used instead of the solve's."""
    if not TORCH:
        return "skipped (no torch)"
    import torch
    from eurelaps_lung.fem.solvers.torch_solver import TorchFEM
    X, T = _cube_mesh()
    faces = np.zeros((0, 3), np.int64)
    U = np.random.default_rng(0).normal(scale=0.5, size=X.shape)
    one = TorchFEM(X, T, faces)
    half = np.arange(len(T)) < len(T) // 2
    split = TorchFEM(X, T, faces, groups=[(np.flatnonzero(half), "neo_hookean", {}, 1.0, None),
                                          (np.flatnonzero(~half), "neo_hookean", {}, 1.0, None)])
    Ut = one.tensor(U)
    f1, f2 = one.internal_forces(Ut, 0.3), split.internal_forces(Ut, 0.3)
    assert torch.allclose(f1, f2, rtol=1e-12, atol=1e-12)
    stiff = TorchFEM(X, T, faces, groups=[(np.flatnonzero(half), "neo_hookean", {}, 1.0, None),
                                          (np.flatnonzero(~half), "neo_hookean", {}, 7.0, 0.3)])
    only = lambda fem, mask: TorchFEM(X, T[mask], faces).internal_forces(Ut, 0.3)
    f_s = stiff.internal_forces(Ut, 0.3)
    assert torch.allclose(f_s, only(stiff, half) + 7.0 * only(stiff, ~half), rtol=1e-10, atol=1e-10)
    F, _ = one.deformation_gradient(Ut)
    K1, Ks = one.elastic_blocks(F, 0.3), stiff.elastic_blocks(F, 0.3)
    assert torch.allclose(Ks[torch.as_tensor(half)], K1[torch.as_tensor(half)]) and \
        torch.allclose(Ks[torch.as_tensor(~half)], 7.0 * K1[torch.as_tensor(~half)])
    nu_own = TorchFEM(X, T, faces, groups=[(np.arange(len(T)), "neo_hookean", {}, 1.0, 0.45)])
    assert torch.allclose(nu_own.internal_forces(Ut, 0.1), one.internal_forces(Ut, 0.45))
    return "split = single to 1e-12; x7 group: forces and tangent x7; own nu used"


def test_linear_orderings():
    """SuperLU with the symmetric ordering and the factorisation kept give the default's solution."""
    import scipy.sparse as sp
    from eurelaps_lung.fem.solvers.nodal import LinearSolver
    rng = np.random.default_rng(0)
    n = 600
    A = sp.random(n, n, density=0.01, random_state=1)
    A = (A + A.T + sp.eye(n) * 10.0 + sp.random(n, n, density=0.002, random_state=2) * 0.1).tocsr()
    b = rng.normal(size=(n, 2))
    x0 = LinearSolver("scipy", False).solve(A, b)
    solve = LinearSolver("scipy", False, "symmetric").factorize(A)
    assert np.allclose(solve(b), x0, rtol=1e-10, atol=1e-12) and np.allclose(solve(b[:, 0]), x0[:, 0], rtol=1e-10)
    try:
        LinearSolver("scipy", False, "metis")
        raise AssertionError("unknown ordering accepted")
    except ValueError:
        pass
    return "symmetric ordering = colamd to 1e-10, factorisation reused for two right-hand sides"


if __name__ == "__main__":
    stubs.run_tests(globals())
