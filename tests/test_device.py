"""The platform rules of eurelaps_lung/fem/solvers/device.py, with the machine faked: which device,
precision, newton_tol and linear solver the standard picks.

    python tests/test_device.py
"""

import stubs
from eurelaps_lung.fem.solvers import device as D


def fake(devices=(), solvers=("superlu_sym", "scipy")):
    """Pretend this machine has these devices (besides cpu) and these linear solvers."""
    D.device_available = lambda k: k == "cpu" or k in devices
    D.linear_available = lambda b: b in solvers


def test_device_order():
    fake(("cuda", "mps"))
    assert D.default_device() == "cuda"
    fake(("mps",))
    assert D.default_device() == "mps" and D.default_device("float32") == "mps"
    assert D.default_device("float64") == "cpu"                 # float64 asked: mps has none
    fake(())
    assert D.default_device() == "cpu"
    assert D.default_dtype("mps") == "float32" and D.default_dtype("cuda") == "float64" == D.default_dtype("cpu")


def test_linear_order():
    fake(solvers=("cudss", "pardiso", "umfpack", "superlu_sym", "scipy"))
    assert D.resolve_linear(None, cuda=True) == "cudss" and D.resolve_linear("auto", cuda=False) == "pardiso"
    fake(solvers=("accelerate", "umfpack", "superlu_sym", "scipy"))          # the research Mac
    assert D.resolve_linear(None, False) == "accelerate" and D.resolve_linear(None, True) == "umfpack"
    fake(solvers=("umfpack", "superlu_sym", "scipy"))                        # macOS < 15.5
    assert D.resolve_linear(None, False) == "umfpack" and D.resolve_linear(None, True) == "umfpack"
    fake(solvers=("superlu_sym", "scipy"))                                   # 3D Slicer, not a Mac
    assert D.resolve_linear(None, False) == "superlu_sym" and D.resolve_linear("scipy") == "scipy"


def test_linear_errors():
    fake(solvers=("superlu_sym", "scipy"))
    for bad, cuda in (("cudss", False), ("pardiso", False), ("accelerate", False), ("mumps", False)):
        try:
            D.resolve_linear(bad, cuda)
        except ValueError:
            continue
        raise AssertionError("%s accepted" % bad)


def test_available():
    fake(("mps",), ("umfpack", "superlu_sym", "scipy"))
    a = D.available()
    assert a["devices"] == ["mps", "cpu"] and a["linear_solvers"] == ["umfpack", "superlu_sym", "scipy"]
    assert a["default"] == {"device": "mps", "dtype": "float32", "linear_solver": "umfpack"}
    return a["default"]


def test_reuse_rule():
    """newton_reuse null: modified Newton only with accelerate on a large mesh."""
    assert D.resolve_reuse("accelerate", 98433) == D.REUSE == 0.8
    assert D.resolve_reuse("accelerate", 3438) == 0.0                     # fast model
    assert D.resolve_reuse("cudss", 98433) == 0.0 == D.resolve_reuse("superlu_sym", 98433)


def test_accelerate_lu():
    """The real Accelerate LU (on a Mac with macOS >= 15.5; skipped elsewhere) against SciPy, the
    ordering kept for a matrix with the same pattern and redone for another."""
    try:
        from eurelaps_lung.fem.solvers.accelerate import AccelerateLU
    except ImportError as e:
        print("  skipped:", e)
        return
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    n = 600
    A = (sp.random(n, n, density=0.01, random_state=2, format="csr") + sp.eye(n) * 3.0).tocsr()
    B = np.random.default_rng(1).standard_normal((n, 3))
    lu = AccelerateLU()
    X = lu.factorize(A)(B)
    assert np.abs(X - spsolve(A.tocsc(), B)).max() < 1e-12 and X.shape == B.shape
    x = lu.factorize(A * 2.0)(B[:, 0])
    assert x.shape == (n,) and np.abs(x - X[:, 0] / 2).max() < 1e-12 and lu.symbolic_count == 1
    A2 = A + sp.eye(n, k=5) * 0.1
    assert np.abs(A2 @ lu.factorize(A2)(B[:, 1]) - B[:, 1]).max() < 1e-12 and lu.symbolic_count == 2
    try:
        lu.factorize(sp.csr_matrix((n, n)) + sp.eye(n, k=1))           # singular
    except RuntimeError:
        return
    raise AssertionError("singular matrix factorised")


if __name__ == "__main__":
    stubs.run_tests(globals())
