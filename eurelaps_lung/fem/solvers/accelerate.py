"""Apple Accelerate sparse LU (linear_solver "accelerate"): the direct solver of macOS, multithreaded.

Accelerate's Sparse API has no Python binding; accelerate.c turns it into plain C functions, built
into libaccsparse.dylib (shipped with the package, universal arm64 + x86_64) and called with ctypes.
LU needs macOS 15.5 or later (SparseFactorizationLU): on an older macOS, or another system, this
module raises ImportError at import, so device.linear_available says no and the standard takes the
next solver.

The tangent is not symmetric (follower pressure), hence LU, not LDL^T. Ordering: METIS nested
dissection (the fastest on the 3.5 mm meshes: karl04 96k dofs 1.9 s vs 4.4 s MT-METIS, 7.1 s AMD;
SuperLU in symmetric mode 137 s; analysis/results.md 7p). Threshold partial pivoting with tolerance
PIVOT_TOL, as SuperLU's diag_pivot_thresh in superlu_sym. The symbolic analysis (ordering) is made
once per sparsity pattern and kept: the tangent's pattern does not change within a run.

    python -m eurelaps_lung.fem.solvers.accelerate            # is it available here, a small check
    python -m eurelaps_lung.fem.solvers.accelerate --build    # rebuild the dylib (needs clang)
"""

import ctypes as C
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "accelerate.c"
LIBRARY = HERE / "libaccsparse.dylib"
MIN_MACOS = (15, 5)
LU, ORDER_METIS = 80, 3                  # SparseFactorizationLU, SparseOrderMetis (Accelerate's enums)
PIVOT_TOL = 0.01
STATUS = {-1: "factorisation failed", -2: "matrix singular", -3: "internal error (memory?)",
          -4: "parameter error"}


def _macos():
    v = platform.mac_ver()[0]
    return tuple(int(x) for x in v.split(".")[:2]) if v else None


def build(out=LIBRARY):
    """Compile accelerate.c into `out` (universal); needs the Xcode command-line tools."""
    import subprocess
    cmd = ["clang", "-O2", "-shared", "-fPIC", "-arch", "arm64", "-arch", "x86_64",
           "-mmacosx-version-min=%d.%d" % MIN_MACOS, "-o", str(out), str(SOURCE), "-framework", "Accelerate"]
    subprocess.run(cmd, check=True)
    return out


def _load():
    if sys.platform != "darwin":
        raise ImportError("linear_solver accelerate: macOS only")
    v = _macos()
    if v is None or v < MIN_MACOS:
        raise ImportError("linear_solver accelerate: needs macOS %d.%d or later (sparse LU), this is %s"
                          % (MIN_MACOS + (platform.mac_ver()[0] or "?",)))
    try:
        lib = C.CDLL(str(LIBRARY))
    except OSError as e:
        raise ImportError("linear_solver accelerate: %s cannot be loaded (%s); rebuild it with "
                          "python -m eurelaps_lung.fem.solvers.accelerate --build" % (LIBRARY.name, e)) from e
    lib.acc_symbolic.restype = C.c_void_p
    lib.acc_symbolic.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.POINTER(C.c_int)]
    lib.acc_numeric.restype = C.c_void_p
    lib.acc_numeric.argtypes = [C.c_void_p, C.c_void_p, C.c_double, C.POINTER(C.c_int)]
    lib.acc_solve.restype = C.c_int
    lib.acc_solve.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int]
    lib.acc_free_numeric.argtypes = [C.c_void_p]
    lib.acc_free_symbolic.argtypes = [C.c_void_p]
    lib.acc_last_error.restype = C.c_char_p
    return lib


if __name__ == "__main__" and "--build" in sys.argv:     # before loading: the dylib may be missing
    print("built", build())
    sys.exit(0)
_lib = _load()


def _error(what, status):
    msg = _lib.acc_last_error().decode(errors="replace")
    return RuntimeError("accelerate %s: status %d (%s)%s" % (what, status, STATUS.get(status, "?"),
                                                            ": " + msg if msg else ""))


class _Symbolic:
    """Ordering + symbolic LU of one pattern (CSC indptr / indices kept alive: Accelerate points to them)."""

    def __init__(self, indptr, indices, n):
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int64)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.n = n
        st = C.c_int(0)
        self.h = _lib.acc_symbolic(n, self.indptr.ctypes.data, self.indices.ctypes.data, LU, ORDER_METIS,
                                   C.byref(st))
        if st.value != 0:
            _lib.acc_free_symbolic(self.h)
            self.h = None
            raise _error("symbolic analysis", st.value)

    def same(self, indptr, indices):
        return (len(indptr) == len(self.indptr) and len(indices) == len(self.indices)
                and np.array_equal(indptr, self.indptr) and np.array_equal(indices, self.indices))

    def __del__(self):
        if getattr(self, "h", None):
            _lib.acc_free_symbolic(self.h)
            self.h = None


class _Numeric:
    """LU factors of one matrix: called as B -> A^-1 B (B a vector or an n x k matrix)."""

    def __init__(self, sym, values):
        self.sym = sym                                    # the factors refer to the symbolic analysis
        self.values = np.ascontiguousarray(values, dtype=np.float64)
        st = C.c_int(0)
        self.h = _lib.acc_numeric(sym.h, self.values.ctypes.data, PIVOT_TOL, C.byref(st))
        if st.value != 0:
            _lib.acc_free_numeric(self.h)
            self.h = None
            raise _error("LU factorisation", st.value)

    def __call__(self, B):
        B = np.asarray(B, dtype=np.float64)
        X = np.array(B.reshape(self.sym.n, -1), dtype=np.float64, order="F", copy=True)
        if _lib.acc_solve(self.h, X.ctypes.data, self.sym.n, X.shape[1]) != 0:
            raise RuntimeError("accelerate solve: no valid factorisation")
        return X.reshape(B.shape)

    def __del__(self):
        if getattr(self, "h", None):
            _lib.acc_free_numeric(self.h)
            self.h = None


class AccelerateLU:
    """factorize(A) -> B -> A^-1 B, the symbolic analysis kept while the pattern does not change."""

    def __init__(self):
        self.sym = None
        self.symbolic_count = 0                           # analyses made (1 per pattern)

    def factorize(self, A):
        A = A.tocsc()
        if not A.has_sorted_indices:
            A = A.copy()
            A.sort_indices()
        n = A.shape[0]
        if A.shape[1] != n:
            raise ValueError("accelerate: square matrix needed, got %s" % (A.shape,))
        if self.sym is None or self.sym.n != n or not self.sym.same(A.indptr, A.indices):
            self.sym = None                               # free the old analysis first
            self.sym = _Symbolic(A.indptr, A.indices, n)
            self.symbolic_count += 1
        return _Numeric(self.sym, A.data)


def _check():
    """A small nonsymmetric system, solved and compared with SciPy."""
    import scipy.sparse as sp
    rng = np.random.default_rng(0)
    n = 2000
    A = sp.random(n, n, density=0.002, random_state=1, format="csr") + sp.eye(n) * 4.0
    b = rng.standard_normal(n)
    lu = AccelerateLU()
    x = lu.factorize(A)(b)
    X = lu.factorize(A * 2.0)(np.column_stack([b, 2 * b]))
    r = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
    print("accelerate LU available (macOS %s, %s): relative residual %.1e, matrix rhs %.1e, analyses %d"
          % (platform.mac_ver()[0], LIBRARY.name, r, np.abs(X[:, 0] - x / 2).max(), lu.symbolic_count))


if __name__ == "__main__":
    _check()
