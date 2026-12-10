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
    fake(solvers=("umfpack", "superlu_sym", "scipy"))                        # the research Mac
    assert D.resolve_linear(None, False) == "umfpack" and D.resolve_linear(None, True) == "umfpack"
    fake(solvers=("superlu_sym", "scipy"))                                   # 3D Slicer
    assert D.resolve_linear(None, False) == "superlu_sym" and D.resolve_linear("scipy") == "scipy"


def test_linear_errors():
    fake(solvers=("superlu_sym", "scipy"))
    for bad, cuda in (("cudss", False), ("pardiso", False), ("mumps", False)):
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


if __name__ == "__main__":
    stubs.run_tests(globals())
