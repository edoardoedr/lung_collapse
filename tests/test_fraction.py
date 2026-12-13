"""The structures as a volume fraction of the tetrahedra (representation "fraction": structure_grid.py
fractions_from_masks / scale_of, TorchFEM tet_scale, the config). The geometry and the config run anywhere;
the torch part is skipped without torch (Mac: env lungfem).

    python tests/test_fraction.py
"""

import numpy as np

import stubs  # noqa: F401  (stand-ins for the heavy libraries)
from test_structures import INPUTS, TORCH, _cube_mesh, cfg


def test_fraction_of_a_tube():
    """A tube of radius 4 mm through a 30 mm cube of 6-tet cells: the volume in the tets (sum phi V) is
    the tube's, phi is 0 far from it and 1 deep inside it."""
    from eurelaps_lung.fem.structure_grid import fractions_from_masks
    X, T = _cube_mesh(n=6)                                      # 5 mm cells
    X = X * 0.5
    h = 0.25
    origin = np.full(3, -1.0)
    n = int(np.ceil(32.0 / h)) + 1
    g = origin[0] + np.arange(n) * h
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    tube = (x - 15.0) ** 2 + (y - 15.0) ** 2 <= 4.0 ** 2      # along z, the whole height
    phi = fractions_from_masks(X, T, {"veins": tube}, origin, h, samples=256)["veins"]
    V = np.abs(np.linalg.det(np.stack([X[T[:, k]] - X[T[:, 0]] for k in (1, 2, 3)], axis=2))) / 6.0
    vol, exact = (phi * V).sum(), np.pi * 16.0 * 30.0
    assert abs(vol / exact - 1) < 0.03, (vol, exact)
    c = X[T].mean(1)
    r = np.hypot(c[:, 0] - 15.0, c[:, 1] - 15.0)
    assert phi[r > 9.0].max() == 0.0 and phi.max() > 0.95
    return "tube volume in the tets %.0f vs %.0f mm3 (%+.1f %%), phi 0 far, up to %.2f inside" % (vol, exact, 100 * (vol / exact - 1), phi.max())


def test_scale():
    """1 + sum (E_ratio - 1) phi: ratio 1 adds nothing, two structures add up."""
    from eurelaps_lung.fem.structure_grid import scale_of
    phi = {"airways": np.array([0.0, 0.5, 1.0, 0.2]), "veins": np.array([0.0, 0.0, 0.0, 0.3])}
    s = scale_of(phi, {"airways": 101.0, "veins": 11.0})
    assert np.allclose(s, [1.0, 51.0, 101.0, 1.0 + 20.0 + 3.0])
    assert np.allclose(scale_of(phi, {"airways": 1.0, "veins": 1.0}), 1.0)
    return "factors 1 / 51 / 101 / 24"


def test_config():
    """fraction: the fast setup, no structure labels needed, the core option structure_fraction with the
    ratios (E_Pa over E); only the stiffness is scaled, so another nu or material is refused."""
    mats = {t: {"E_ratio": 100.0, "nu": 0.30} for t in ("airways", "arteries", "veins")}
    trees = {t: INPUTS[t] for t in mats}
    c = cfg(trees, mats, representation="fraction", solver={"core": "torch"})
    assert c.model == "accurate" and c.representation == "fraction" and c.setup_dir.name == "setup"
    assert not c.fem_setup.structures
    o = c.solver_options()
    assert "structure_materials" not in o and o["structure_fraction"]["voxel_mm"] == 0.75
    assert {k: v["E_ratio"] for k, v in o["structure_fraction"]["structures"].items()} == {t: 100.0 for t in mats}
    assert o["structure_fraction"]["structures"]["veins"]["file"].endswith("c.vtk")
    absolute = cfg(trees, {"veins": {"E_Pa": 5000.0, "nu": 0.30}}, E=1000.0, representation="fraction",
                   solver={"core": "torch"}).solver_options()
    assert absolute["structure_fraction"]["structures"]["veins"]["E_ratio"] == 5.0
    for bad in ({"veins": {"E_ratio": 100.0, "nu": 0.45}},                     # nu not the parenchyma's
                {"veins": {"name": "mooney_rivlin", "E_ratio": 100.0, "nu": 0.30}}):
        try:
            cfg(trees, bad, representation="fraction")
            raise AssertionError("accepted %s" % bad)
        except ValueError as e:
            assert "fraction" in str(e)
    try:
        cfg(trees, mats, representation="fraction", solver={"core": "warp"}).solver_options()
        raise AssertionError("warp accepted")
    except ValueError:
        pass
    return "fast setup, ratios to the core (E_Pa / E = 5), other nu / material and warp refused"


def test_tet_scale():
    """TorchFEM tet_scale: ones = no scale; a uniform c = c times the forces; per-tet factors scale each
    tet's forces and tangent, and the tangent stays the derivative of the forces (finite differences)."""
    if not TORCH:
        return "skipped (no torch)"
    import torch
    from eurelaps_lung.fem.solvers.torch_solver import TorchFEM
    X, T = _cube_mesh()
    faces = np.zeros((0, 3), np.int64)
    U = np.random.default_rng(0).normal(scale=0.5, size=X.shape)
    one = TorchFEM(X, T, faces)
    Ut = one.tensor(U)
    f1 = one.internal_forces(Ut, 0.3)
    assert torch.equal(TorchFEM(X, T, faces, tet_scale=np.ones(len(T))).internal_forces(Ut, 0.3), f1)
    assert torch.allclose(TorchFEM(X, T, faces, tet_scale=np.full(len(T), 7.0)).internal_forces(Ut, 0.3), 7.0 * f1)
    s = 1.0 + 99.0 * np.random.default_rng(1).random(len(T))
    sc = TorchFEM(X, T, faces, tet_scale=s)
    F, _ = one.deformation_gradient(Ut)
    assert torch.allclose(sc.elastic_blocks(F, 0.3), one.elastic_blocks(F, 0.3) * one.tensor(s)[:, None, None, None, None])
    # tangent vs finite differences of the forces, one random direction
    fe = sc
    dU = np.random.default_rng(2).normal(size=X.shape)
    eps = 1e-6
    fd = (fe.internal_forces(fe.tensor(U + eps * dU), 0.3) - fe.internal_forces(fe.tensor(U - eps * dU), 0.3)) / (2 * eps)
    Kb = fe.elastic_blocks(fe.deformation_gradient(Ut)[0], 0.3).cpu().numpy()   # (E, 4, 4, 3, 3)
    df = np.zeros_like(U)
    np.add.at(df, T.ravel(), np.einsum("tabij,tbj->tai", Kb, dU[T]).reshape(-1, 3))
    err = np.abs(df - fd.cpu().numpy()).max() / np.abs(df).max()
    assert err < 1e-6, err
    return "ones = none, x7 uniform = 7 f, per-tet factors on forces and tangent, tangent vs FD %.1e" % err


if __name__ == "__main__":
    stubs.run_tests(globals())
