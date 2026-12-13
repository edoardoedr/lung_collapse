"""Where a run computes: the device and precision of the assembly, and the sparse linear solver.

The one place with the platform rules (the standard, the user 2026-12-10: "on a Mac Metal must be
used when available"); the torch core (device, dtype) and nodal.LinearSolver (every P1 core, Warp
too) ask here and decide nothing themselves. Change the rules here (tests/test_device.py checks them).
The Warp core picks its own device (wp.get_device: cuda if available).

    device (solver.device)          null = the first available of DEVICE_ORDER: cuda > mps > cpu
                                    (mps skipped when float64 is asked explicitly: it has none)
    dtype (solver.dtype, torch)     null = float32 on mps, float64 elsewhere; a float32 assembly
                                    raises newton_tol to FLOAT32_NEWTON_TOL (the residual's floor)
    linear_solver (solver.linear_solver)
                                    null = the first installed of LINEAR_ORDER[cuda | host]:
                                    cudss > pardiso > umfpack > superlu_sym on a CUDA device,
                                    accelerate > pardiso > umfpack > superlu_sym otherwise

Why this order (analysis/results.md 7j, karl04, 3.4k free dofs): cuDSS on the server GPU; MKL Pardiso
on x86 CPUs; UMFPACK 25 ms vs SuperLU 65 ms per factorisation on an M2, but GPL and no wheels
(scikit-umfpack from conda-forge: research machines, never a dependency); SuperLU in symmetric mode
48 ms, in SciPy, so everywhere. Apple Accelerate's sparse LU (macOS >= 15.5, accelerate.py: shipped
with the package, so also in 3D Slicer on a Mac) is first on the host: on the 3.5 mm meshes of the
tree models it factorises in 1.9 s what SuperLU does in 137 s (karl04, 96k dofs, results 7p). mps
is not faster than the cpu at this mesh size, and its float32 assembly moves the surface by ~1e-5 mm:
it is used by the user's choice.

    newton_reuse (solver.newton_reuse)
                                    null = REUSE (0.8) with accelerate on a mesh of at least
                                    REUSE_MIN_DOFS free dofs (the factorisation ~10x an assembly there),
                                    else 0 (fast model; cuDSS / Pardiso, where it made patient_2's first
                                    solve fail on the server GPU, 2026-12-11)

Modified Newton on a Mac (results 7p): karl04 accurate (98k dofs, Metal + Accelerate) the collapse step
965 -> 749 s, the surface within 1e-5 mm; on the 10 mm mesh the factorisation costs less than an
assembly and the reuse does not pay (results 7j).

`available()` lists what this machine has (for a device selector, e.g. the Slicer extension).
torch is imported only inside the functions: this module imports without it.
"""

import importlib
import logging

log = logging.getLogger(__name__)

DEVICE_ORDER = ("cuda", "mps", "cpu")
DTYPES = ("float64", "float32")
FLOAT32_NEWTON_TOL = 1e-6        # smallest newton_tol with a float32 assembly (results 7j)

LINEAR_SOLVERS = ("cudss", "accelerate", "pardiso", "umfpack", "superlu_sym", "scipy")
LINEAR_ORDER = {"cuda": ("cudss", "pardiso", "umfpack", "superlu_sym"),
                "host": ("accelerate", "pardiso", "umfpack", "superlu_sym")}
LINEAR_MODULES = {"cudss": "nvmath", "accelerate": "eurelaps_lung.fem.solvers.accelerate",
                  "pardiso": "pypardiso", "umfpack": "scikits.umfpack", "superlu_sym": "scipy", "scipy": "scipy"}


# ---- devices ----
def device_available(kind):
    """True if torch can compute on this device kind here (cuda, mps, cpu)."""
    if kind == "cpu":
        return True
    try:
        import torch
    except Exception:                                    # noqa: BLE001
        return False
    if kind == "cuda":
        return bool(torch.cuda.is_available())
    if kind == "mps":
        mps = getattr(torch.backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    return False


def default_device(dtype=None):
    """device null: the first available of DEVICE_ORDER (mps skipped with dtype "float64")."""
    for kind in DEVICE_ORDER:
        if kind == "mps" and dtype == "float64":
            continue
        if device_available(kind):
            return kind
    return "cpu"


def default_dtype(device_kind):
    """dtype null: float32 on mps (no float64 there), float64 elsewhere."""
    return "float32" if device_kind == "mps" else "float64"


def resolve_torch(device=None, dtype=None, newton_tol=None):
    """(device, dtype, newton_tol) for the torch core from the solver options (None = the standard).
    Raises on a device that is unknown or not available here, or mps with float64."""
    import torch
    if dtype is not None and dtype not in DTYPES:
        raise ValueError("torch solver: dtype must be null, %s, not %r" % (" or ".join(DTYPES), dtype))
    dev = device or default_device(dtype)
    kind = torch.device(dev).type
    if kind not in DEVICE_ORDER:
        raise ValueError("torch solver: device must be %s, not '%s'" % (", ".join(DEVICE_ORDER), dev))
    dtype = dtype or default_dtype(kind)
    if kind == "mps" and dtype != "float32":
        raise ValueError("torch solver: device mps needs dtype float32 (the Apple GPU has no float64)")
    if not device_available(kind):
        raise ValueError("torch solver: device %s is not available here%s: use %s"
                         % (kind, " (the GPU of Apple-silicon Macs, with a torch built for macOS)" if kind == "mps"
                            else "", " or ".join(k for k in DEVICE_ORDER if k != kind and device_available(k))))
    if dtype == "float32" and newton_tol is not None and newton_tol < FLOAT32_NEWTON_TOL:
        log.info("float32 assembly: newton_tol %g -> %g (the float32 residual's rounding floor)",
                 newton_tol, FLOAT32_NEWTON_TOL)
        newton_tol = FLOAT32_NEWTON_TOL
    return dev, dtype, newton_tol


# ---- linear solvers ----
def linear_available(backend):
    """True if the backend's library imports (not only ImportError: a missing MKL / CUDA library
    raises OSError & co. at import)."""
    try:
        importlib.import_module(LINEAR_MODULES[backend])
        return True
    except Exception:                                    # noqa: BLE001
        return False


def resolve_linear(backend=None, cuda=False):
    """linear_solver for a core on a CUDA device (cuda=True) or on the host; None / "auto" = the
    first installed of LINEAR_ORDER. Raises on an unknown or missing one, or cudss off CUDA."""
    if backend in (None, "auto"):
        return next((b for b in LINEAR_ORDER["cuda" if cuda else "host"] if linear_available(b)), "superlu_sym")
    if backend not in LINEAR_SOLVERS:
        raise ValueError("linear_solver must be null (auto), %s, not %r" % (", ".join(LINEAR_SOLVERS), backend))
    if backend == "cudss" and not cuda:                  # fail here, not as a Newton failure later
        raise ValueError("linear_solver cudss needs a CUDA device")
    if not linear_available(backend):
        raise ValueError("linear_solver %s: its library is not installed (%s)" % (backend, LINEAR_MODULES[backend]))
    return backend


REUSE = 0.8
REUSE_MIN_DOFS = 30000


def resolve_reuse(backend, n_free):
    """newton_reuse null: REUSE with accelerate on n_free >= REUSE_MIN_DOFS, else 0."""
    return REUSE if backend == "accelerate" and n_free >= REUSE_MIN_DOFS else 0.0


# ---- what this machine has ----
def available():
    """What this machine offers, and what the standard picks:
    {"devices": [...], "linear_solvers": [...], "default": {"device", "dtype", "linear_solver"}}."""
    devices = [k for k in DEVICE_ORDER if device_available(k)]
    dev = default_device()
    return {"devices": devices,
            "linear_solvers": [b for b in LINEAR_SOLVERS if linear_available(b)],
            "default": {"device": dev, "dtype": default_dtype(dev), "linear_solver": resolve_linear(None, dev == "cuda")}}


if __name__ == "__main__":                               # python -m eurelaps_lung.fem.solvers.device
    import json
    print(json.dumps(available(), indent=1))
