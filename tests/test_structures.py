"""The structures inside the lung (tumour, airways, arteries, veins: config, fem/structures.py,
fem/structure_grid.py, the torch core's material per tetrahedron, the tracker of a tree). The config part
runs anywhere; the grid needs VTK, the material groups torch (skipped without them).

    python tests/test_structures.py
"""

import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np

import stubs
from eurelaps_lung.config import STRUCTURES, load_config



def _real(name):
    """True when the library itself is installed (not stubs.py's stand-in)."""
    spec = importlib.util.find_spec(name)
    return spec is not None and not isinstance(spec.loader, stubs._Finder)


REAL_VTK, TORCH = _real("vtkmodules"), _real("torch")

BASE = {"patient": "p", "data_dir": ".", "output_dir": "out", "inputs": {"inflated": "lung.vtk"},
        "physics": {"E_Pa": 1000.0}}
INPUTS = {"tumour": "t.vtk", "airways": "a.vtk", "arteries": "b.vtk", "veins": "c.vtk"}
MATS = {"tumour": {"E_Pa": 5000.0, "nu": 0.45}, "airways": {"E_Pa": 50000.0, "nu": 0.45},
        "arteries": {"E_Pa": 10000.0, "nu": 0.4}, "veins": {"E_Pa": 8000.0, "nu": 0.4}}


def cfg(inputs=None, mats=None, E=1000.0, representation="conforming", **top):
    raw = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}
    raw["physics"] = {"E_Pa": E, "materials": dict(mats or {})}
    raw["inputs"] = dict(raw["inputs"], **(inputs or {}))
    if representation is not None:
        raw["fem_setup"] = {"structures": {"representation": representation}}
    raw.update(top)
    return load_config(raw, base_dir=tempfile.gettempdir())


def test_config():
    """Structures passive by default (model fast, the fast setup); a material of its own makes the model
    accurate, with its own setup folder named from its content and each structure's stiffness relative to the
    parenchyma for the core (labels = index in STRUCTURES + 1); a material without an input is unused; the
    representation in the mesh must be given; the structures do not touch the solver numerics."""
    fast = cfg()
    assert fast.model == "fast" and fast.setup_dir.name == "setup" and not fast.fem_setup.structures
    passive = cfg(INPUTS)                                       # all given, all "parenchyma"
    assert passive.model == "fast" and passive.setup_dir.name == "setup" and not passive.fem_setup.structures
    assert set(passive.inside) == set(STRUCTURES) and passive.tumour.name == "t.vtk"
    unused = cfg({"tumour": "t.vtk"}, {"arteries": MATS["arteries"]})   # arteries' material, no arteries
    assert unused.model == "fast"
    acc = cfg(INPUTS, MATS)
    assert acc.model == "accurate" and acc.setup_dir.name == "setup_conforming_tumour-airways-arteries-veins" \
        and set(acc.fem_setup.structures) == set(STRUCTURES)
    mixed = cfg(INPUTS, {k: MATS[k] for k in ("arteries", "veins")})    # the tumour and airways passive
    assert set(mixed.fem_setup.structures) == {"arteries", "veins"} and set(mixed.own_materials) == {"arteries", "veins"}
    assert mixed.setup_dir.name == "setup_conforming_arteries-veins"
    assert cfg(representation=None).model == "fast"                    # no structure of its own: not needed
    for rep in (None, "voxels"):                                        # needed, and one of REPRESENTATIONS
        try:
            cfg(INPUTS, MATS, representation=rep)
            raise AssertionError("representation %r accepted" % rep)
        except ValueError as e:
            assert "representation" in str(e)
    o = cfg(INPUTS, MATS, solver={"core": "torch"}).solver_options()
    assert "newton_reuse" not in o and set(o["structure_materials"]) == {1, 2, 3, 4}, o
    from eurelaps_lung.fem.structures import solver_materials
    sm = solver_materials(acc)
    assert {k: (v["E_ratio"], v["nu"]) for k, v in sm.items()} == {1: (5.0, 0.45), 2: (50.0, 0.45), 3: (10.0, 0.4), 4: (8.0, 0.4)}
    for kw in (dict(inputs=INPUTS, mats={"arteries": {"E_Pa": 1e4}}),           # no nu
               dict(inputs=INPUTS, mats={"veins": "steel"}),                    # neither parenchyma nor a dict
               dict(inputs={"trees": {"airways": "a.vtk"}}),                    # the 0.5.0 draft keys
               dict(model="accurate"),
               dict(inputs={"bones": "x.vtk"})):
        try:
            cfg(**kw)
            raise AssertionError("accepted %s" % kw)
        except ValueError:
            pass
    try:
        cfg(INPUTS, MATS, E={"fit": True, "init": 1000.0, "bounds": [100, 10000]})
        raise AssertionError("own materials with E fitted accepted")
    except NotImplementedError:
        pass
    return ("passive = fast; own material = accurate, setup named by content, representation required, numerics "
            "untouched, ratios 5/50/10/8 on labels 1-4; bad keys refused")


def test_ratio_materials():
    """E_ratio (times the parenchyma's E) instead of E_Pa: the core's ratio is the one given, whatever E,
    and E can be fitted; E_Pa and E_ratio together (or neither) are refused; E fitted with one absolute E
    among them is still refused."""
    from eurelaps_lung.fem.structures import solver_materials
    ratio = {"airways": {"E_ratio": 50.0, "nu": 0.45}, "veins": {"E_ratio": 10.0, "nu": 0.4}}
    inputs = {"airways": "a.vtk", "veins": "c.vtk"}
    free = {"fit": True, "init": 1000.0, "bounds": [100, 10000]}
    for E in (300.0, 4000.0, free):
        c = cfg(inputs, ratio, E=E)
        assert c.model == "accurate" and set(c.fem_setup.structures) == {"airways", "veins"}
        sm = solver_materials(c)
        assert {k: (v["E_ratio"], v["nu"]) for k, v in sm.items()} == {2: (50.0, 0.45), 4: (10.0, 0.4)}, sm
    assert cfg(inputs, ratio, E=free).physics.E_Pa.fit
    for mats in ({"veins": {"E_Pa": 1e4, "E_ratio": 10.0, "nu": 0.4}}, {"veins": {"nu": 0.4}},
                 {"veins": {"E_ratio": -1.0, "nu": 0.4}}):
        try:
            cfg(inputs, mats)
            raise AssertionError("accepted %s" % mats)
        except ValueError:
            pass
    try:
        cfg(inputs, dict(ratio, veins={"E_Pa": 1e4, "nu": 0.4}), E=free)
        raise AssertionError("E fitted with an absolute E accepted")
    except NotImplementedError as e:
        assert "veins" in str(e) and "airways" not in str(e)
    return "E_ratio kept at any E and with E fitted; E_Pa + E_ratio, neither, negative refused; absolute E still blocks the E fit"


def test_predict_overrides():
    """predict presets (MODEL_PRESETS): fast keeps the structures passive; fraction / conforming give the three
    trees the preset's material, the representation and the 3.5 mm mesh, need the three trees, keep the tumour
    passive unless a material is given; "accurate" is the fraction; each config loads (fraction: the trees'
    nu and law are the parenchyma's)."""
    from eurelaps_lung.predict import MODEL_PRESETS, model_name, structure_overrides
    trees = {"airways": "/x/a.vtk", "arteries": "/x/r.vtk", "veins": "/x/v.vtk"}
    o = structure_overrides({"tumour": "/x/t.vtk", "veins": "/x/v.vtk"})
    assert o == ["inputs.tumour=/x/t.vtk", "inputs.veins=/x/v.vtk"], o
    for model in ("fraction", "conforming"):
        o = structure_overrides(dict(trees, tumour="/x/t.vtk"), model)
        m = MODEL_PRESETS[model]["tree_material"]
        assert sum(x.startswith("physics.materials.") for x in o) == 3, o          # the tumour stays passive
        assert all(("physics.materials.%s=" % t) + json.dumps(m) in o for t in trees), o
        assert "fem_setup.structures.representation=%s" % model in o and "fem_setup.mesh_size_mm=3.5" in o, o
        c = cfg({k: Path(v).name for k, v in trees.items()}, {t: m for t in trees}, representation=model)
        assert c.model == "accurate" and c.representation == model, c.representation
    o = structure_overrides(trees, "conforming", {"tumour": {"E_ratio": 5.0, "nu": 0.45}})
    assert not any(x.startswith("physics.materials.tumour") for x in o)       # no tumour input: no material
    assert model_name("accurate") == "fraction" and model_name(None) == "fast"
    for args in (({"veins": "/x/v.vtk"}, "fraction"), ({"bones": "/x"},), ({"veins": "/x"}, "exact"),
                 (trees, "fast", {"veins": {"E_ratio": 10.0, "nu": 0.3}})):
        try:
            structure_overrides(*args)
            raise AssertionError("accepted %s" % (args,))
        except ValueError:
            pass
    return "fast passive; fraction / conforming: trees 100x, representation, 3.5 mm, three trees needed; bad inputs refused"


def test_structure_grid():
    """A straight tube of radius 5 mm in a ball: radius found, size limited along it, tets tagged by centroid."""
    if not REAL_VTK:
        return "skipped (no VTK)"
    from vtkmodules.vtkFiltersSources import vtkCylinderSource, vtkSphereSource
    from vtkmodules.vtkFiltersCore import vtkTriangleFilter
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from eurelaps_lung.fem.structure_grid import StructureGrid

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
    g = StructureGrid(tri(sph), {"arteries": tri(cyl)}, voxel_mm=0.5)
    P, r = g.medial["arteries"]
    assert len(P) and abs(np.median(r) - 5.0) < 0.6, np.median(r)
    lh = g.local_h(1.5, 2.0, 8.0)
    assert len(lh) and np.allclose(lh[:, 3], 7.5, atol=0.9), np.unique(lh[:, 3].round(1))
    assert list(g.labels_at(np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 39.0, 0.0], [0.0, 45.0, 0.0]]))) == [3, 0, 3, 0]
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
    """SuperLU in symmetric mode (superlu_sym) and the factorisation kept give plain SuperLU's solution."""
    import scipy.sparse as sp
    from eurelaps_lung.fem.solvers.nodal import LinearSolver
    rng = np.random.default_rng(0)
    n = 600
    A = sp.random(n, n, density=0.01, random_state=1)
    A = (A + A.T + sp.eye(n) * 10.0 + sp.random(n, n, density=0.002, random_state=2) * 0.1).tocsr()
    b = rng.normal(size=(n, 2))
    x0 = LinearSolver("scipy", False).solve(A, b)
    solve = LinearSolver("superlu_sym", False).factorize(A)
    assert np.allclose(solve(b), x0, rtol=1e-10, atol=1e-12) and np.allclose(solve(b[:, 0]), x0[:, 0], rtol=1e-10)
    try:
        LinearSolver("metis", False)
        raise AssertionError("unknown linear solver accepted")
    except ValueError:
        pass
    return "superlu_sym = scipy to 1e-10, factorisation reused for two right-hand sides"


if __name__ == "__main__":
    stubs.run_tests(globals())
