"""Shared by the P1 cores that assemble the system themselves (warp, torch): everything except the
assembly. Same physics, options and load path as GetFEMSolver; residual convention R(U) = 0 with

    R = f_int(U)                                      hyperelastic material (GetFEM default: common.py)
      + pressure_sign * q_k * J F^-T N               per region (P1 flat face: current area vector / 3)
      + (k/2e) (pos(g)^2 - pos(g-e)^2) wallN         wall penalty on the non-clamped faces, g = u.wallN - wallG

u = 0 on the nodes of the clamped faces (eliminated). Everything in float64.

A core subclasses NodalSolver and implements _assemble (residual over all dofs and tangent blocks,
see _csr for their layout) and _dfint_dnu. Here: mesh preparation, sparsity, linear solvers,
GetFEM-like Newton with the load path and the wall rounds, Jacobian dU/d(q, nu), state, export.

options: the GetFEMSolver ones (order must be 1), plus
  wall_update    "outer" (as GetFEMSolver): Newton solves with the wall linearisation fixed,
                 alternated with re-linearisations until the gap settles (wall_max_updates,
                 wall_settle_mm); the wall term is integrated at the face vertices (nodal rule).
                 "potential": the wall is a smooth field (wall_field.py: smoothed signed distance
                 phi on a grid, C2 interpolation; fem_setup wall grid), evaluated at the current
                 position of every surface node: R_i += a_i w(g_i) grad phi(x_i), g_i = phi(x_i) -
                 margin_i, a_i = reference area of the node on the non-clamped faces, w the same
                 force law (wall_stiffness, wall_eps), tangent a_i [w' grad phi grad phi^T + w
                 Hess phi] (exact). Contact is part of the one Newton solve: no rounds, no
                 linearisation to keep, and the Jacobian is exact
  linear_solver  None (auto) | cudss | pardiso | umfpack | superlu_sym | scipy: the choice and its
                 rules are in device.py (resolve_linear, LINEAR_ORDER)
  newton_reuse   0 (default) = a new tangent and factorisation at every Newton iteration (GetFEM's
                 Newton). r > 0 = modified Newton (Domenico Riggio's branch, 2026-12-09): after a full
                 step (line search alpha 1) that brings |R|_1 below r x the last, the next iteration
                 keeps the factorisation and skips the tangent assembly. The residual and the
                 convergence test are unchanged (same equilibrium; the fit Jacobian assembles a fresh
                 tangent). Keeps the factor with superlu_sym, scipy, umfpack; cudss and pardiso solve
                 anew (only the tangent assembly is saved)
  newton_reuse_max  most consecutive iterations on one factorisation (0 = no limit): with r 0.8 a
                 run of 20 %-steps would need ~60 iterations for 6 decades (> newton_maxit)
  adaptive_steps false: fixed sub-steps (load_steps ladders); true: load steps halve on failure and
                 double after success (common.adaptive_path), down to min_load_step of the path
  max_solve_s    None, or seconds after which one solve() gives up (counted as failed)
  barrier        None, or {"phi": .., "stiffness": .., "onset": ..}: limit of compression
                 (METHODOLOGY.md 3.4.1), J >= phi in every tet. Energy per reference volume
                 kappa <J_on - J>+^3 / (J - phi), J_on = phi + onset (E = 1): zero above J_on
                 (the material's own response), C2 there, unbounded at phi. Added here, after the
                 core's assembly, so every core and material gets it (force and tangent analytic:
                 barrier_active, on the active tets only, its blocks added into the core's tangent);
                 the torch core with its tangent on the GPU adds the same terms itself (core_barrier).
                 A Newton trial with J <= phi in a tet is rejected as an inverted one
  embedded       None, or {"segment_mm": s, "trees": {name: {"E_ratio": r, "file": centreline} or
                 {"E_ratio", "points", "lines", "radius"}}}: trees as axial 1D elements on their
                 centrelines, tied to the tets by barycentric coordinates (embedded.py: energy, force,
                 exact tangent). Added here after the core's assembly like the barrier (every core and
                 material; on the GPU tangent through DeviceTangent.add); their tangent entries are
                 part of the sparsity

Body force (set_body): a constant force per unit reference volume, direction d, magnitude `body`
passed to solve() (relative to E, per mm): R -= body * d * V_t / 4 on the nodes of every tet. It
is the change of the lung's weight when the patient position differs between the reference and
the collapse (load.py); it follows the same load path as the pressures.

Failed Newton runs are counted by reason in stats() (fail_inverted, fail_maxit, fail_linear,
fail_nonfinite, fail_time; fail_unsettled = wall rounds exhausted without settling). With self.trace = [] every Newton iteration is appended to it
(scripts/wall_diagnose.py).

Known differences from GetFEM, by construction (see scripts/compare_warp_getfem.py):
  - Newton follows GetFEM's classical Newton as documented in its source: convergence when
    min(|R|_1, |dU|_1 / |U|_1) <= newton_tol, "simplest" line search (accept if |R|_1 does not
    exceed 1.5x the current one, else step x 3/5 down to 1e-3). GetFEM divides |R|_1 by an
    "approximate external load" norm when the model provides one; here it is taken as 1.
  - wall term integrated with the IM_TRIANGLE(3) face rule (4 points, negative centre weight),
    assumed to be what IM_TETRAHEDRON(3) uses on faces.
"""

import logging
import time

import numpy as np
import scipy.sparse as sp

from ..geometry import WallDistance
from ..wall_field import penalty
from .base import ForwardSolver
from .common import DEFAULTS as GETFEM_DEFAULTS
from .common import adaptive_path, ramps, wall_gap_change
from .device import resolve_linear

log = logging.getLogger(__name__)


class _QuietNvmath(logging.Filter):
    """nvmath logs on the root logger at every cuDSS solve: ~20 INFO lines (phases, timings) and a
    warning about the multithreading library (it only concerns the speed of host-side planning).
    Drop those; other nvmath warnings and errors go through."""
    def filter(self, record):
        if "nvmath" not in record.pathname.replace("\\", "/"):
            return True
        return record.levelno >= logging.WARNING and "No multithreading interface library" not in record.getMessage()


logging.getLogger().addFilter(_QuietNvmath())

DEFAULTS = {**GETFEM_DEFAULTS, "linear_solver": None, "barrier": None, "newton_reuse": 0.0, "newton_reuse_max": 4,
            "embedded": None}


def barrier_terms(F, G, V, phi, kappa, onset, compute_K):
    """Compression barrier of the tets: energy kappa b(J) per reference volume, b = s^3 / d,
    s = <J_on - J>+, d = J - phi, J_on = phi + onset. F (E, 3, 3), G (E, 4, 3) shape-function
    gradients, V (E,) reference volumes. Returns (J, energy (E,), nodal forces (E, 4, 3), tangent
    blocks (E, 4, 4, 3, 3) or None); None when J <= phi in a tet.

        P = kappa b'(J) J F^-T,      dP/dF = kappa [b'' J^2 H (x) H + b' J (H (x) H - H [x] H)],  H = F^-T
        b'  = -3 s^2 / d - s^3 / d^2,      b'' = 6 s / d + 6 s^2 / d^2 + 2 s^3 / d^3
    so with h_a = H grad N_a: f_a = V kappa b' J h_a and
    K[a, b] = V kappa [(b'' J^2 + b' J) h_a h_b^T - b' J h_b h_a^T]."""
    J, e, act, fa, Ka = barrier_active(F, G, V, phi, kappa, onset, compute_K)
    if e is None:
        return J, None, None, None
    f = np.zeros(G.shape)
    f[act] = fa
    K = None
    if compute_K:
        K = np.zeros((len(J), 4, 4, 3, 3))
        K[act] = Ka
    return J, e, f, K


def barrier_active(F, G, V, phi, kappa, onset, compute_K):
    """barrier_terms on the active tets only (J < J_on), what the assembly uses: (J, energy (E,),
    indices of the active tets (A,), their nodal forces (A, 4, 3), their tangent blocks (A, 4, 4, 3, 3)
    or None); energy None when J <= phi in a tet."""
    J = np.linalg.det(F)
    if not np.all(J > phi):
        return J, None, None, None, None
    s = np.maximum(phi + onset - J, 0.0)
    d = J - phi
    e = kappa * s ** 3 / d
    act = np.flatnonzero(s > 0.0)
    H = np.linalg.inv(F[act]).transpose(0, 2, 1)
    h = np.einsum("eij,eaj->eai", H, G[act])                    # (A, 4, 3)
    w = V[act] * kappa
    Ja, sa, da = J[act], s[act], d[act]
    b1 = -3.0 * sa ** 2 / da - sa ** 3 / da ** 2
    f = (w * b1 * Ja)[:, None, None] * h
    K = None
    if compute_K:
        b2 = 6.0 * sa / da + 6.0 * sa ** 2 / da ** 2 + 2.0 * sa ** 3 / da ** 3
        c1 = w * (b2 * Ja ** 2 + b1 * Ja)
        c2 = w * b1 * Ja
        K = (c1[:, None, None, None, None] * np.einsum("eai,ebk->eabik", h, h)
             - c2[:, None, None, None, None] * np.einsum("ebi,eak->eabik", h, h))
    return J, e, act, f, K


# vertex rule (GetFEM IM_NC(2,1)): the wall force of a node depends on its own gap only
NODAL_QUAD_B = np.eye(3)
NODAL_QUAD_W = np.full(3, 1.0 / 3.0)

# GetFEM simplest_newton_line_search defaults
LS_MAX_RATIO, LS_MIN_ALPHA, LS_MULT = 1.5, 1e-3, 0.6


def mesh_arrays(problem, name="solver"):
    """The mesh as the P1 cores use it: (X (n, 3), tets (m, 4) positively oriented, Dm (m, 3, 3) edges
    from node 0 as columns, faces (T, 3) volume node indices oriented outward with face i = surface
    triangle i, area0 (T,) reference face areas). Shared by NodalSolver and fem/torch_physics.py, so
    that a displacement of one is a displacement of the other."""
    X = np.asarray(problem.nodes, float)
    T = np.asarray(problem.tets, np.int64).copy()

    def edges(T):
        return np.stack([X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]], X[T[:, 3]] - X[T[:, 0]]], axis=2)
    neg = np.linalg.det(edges(T)) < 0
    T[neg] = T[neg][:, [0, 2, 1, 3]]
    Dm = edges(T)                                                # columns = edges from node 0
    if np.any(np.linalg.det(Dm) <= 0):
        raise RuntimeError("degenerate tetrahedra in the volume mesh")

    # boundary faces = surface triangles, 1:1, oriented outward
    faces = np.asarray(problem.faces, np.int64).copy()
    loc = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    allf, allo = T[:, loc].reshape(-1, 3), T[:, [0, 1, 2, 3]].reshape(-1)
    key, inv, cnt = np.unique(np.sort(allf, axis=1), axis=0, return_inverse=True, return_counts=True)
    outer = cnt[inv.ravel()] == 1
    okey = np.sort(allf[outer], axis=1)
    if len(okey) != len(faces) or not np.array_equal(np.unique(okey, axis=0), np.unique(np.sort(faces, axis=1), axis=0)):
        raise RuntimeError("%s boundary (%d faces) does not match the surface (%d triangles)"
                           % (name, len(okey), len(faces)))
    opp = dict(zip(map(tuple, okey), allo[outer]))
    oppv = np.array([opp[tuple(k)] for k in np.sort(faces, axis=1)])
    nrm = np.cross(X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, X[faces].mean(1) - X[oppv]) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    area0 = 0.5 * np.linalg.norm(np.cross(X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]]), axis=1)
    return X, T, Dm, faces, area0


class LinearSolver:
    """Sparse direct solve A X = B (B: vector or matrix), numpy in and out. A is a scipy CSR matrix on
    the host, or a tangent kept on the GPU by the core (torch_solver.DeviceTangent: it solves itself
    with cuDSS, the factorisation kept while its values do not change)."""

    def __init__(self, backend, cuda):
        self.backend = resolve_linear(backend, cuda)     # the rules: device.py
        self.fallbacks = 0                              # superlu_sym factorisations redone by scipy;
        #                                                 DeviceTangent: solves redone by a one-shot cuDSS

    def solve(self, A, B):
        if not sp.issparse(A):
            return A.solve(B)
        if self.backend in ("cudss", "pardiso"):
            return self._solve_once(A, B)
        return self.factorize(A)(B)

    def factorize(self, A):
        """A function B -> A^-1 B (vector or matrix) that keeps the factorisation (newton_reuse).
        superlu_sym / scipy: SuperLU's factor; umfpack: UMFPACK's for one right-hand side, SuperLU
        (symmetric mode, made on first use) for many; cudss / pardiso on the host: solved anew at each
        call; a DeviceTangent: its own (refactorised only when its values changed)."""
        if not sp.issparse(A):
            return A.solve
        if self.backend in ("cudss", "pardiso"):
            return lambda B: self._solve_once(A, B)
        A = A.tocsc()
        cache = {}

        def superlu(B):
            if "lu" not in cache:
                cache["lu"], cache["sym"] = self._superlu(A, self.backend != "scipy")
            x = cache["lu"].solve(B)
            if cache["sym"] and not np.all(np.isfinite(x)):         # symmetric mode broke down
                self.fallbacks += 1
                cache["lu"], cache["sym"] = self._superlu(A, False)
                x = cache["lu"].solve(B)
            return x

        if self.backend != "umfpack":
            return superlu
        import scikits.umfpack as um
        umf = um.splu(A)                                # one right-hand side at a time: the Jacobian's
        return lambda B: umf.solve(B) if np.ndim(B) == 1 else superlu(B)   # many go to SuperLU (2.6 vs 0.3 s)

    def _superlu(self, A, symmetric):
        """(SuperLU factor, symmetric mode used): symmetric mode (superlu_sym), plain if it fails."""
        from scipy.sparse.linalg import splu
        if symmetric:
            try:
                return splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01,
                            options=dict(SymmetricMode=True)), True
            except RuntimeError:                        # singular in symmetric mode
                self.fallbacks += 1
        return splu(A), False

    def _solve_once(self, A, B):
        if self.backend == "cudss":
            from nvmath.sparse.advanced import DirectSolver
            with DirectSolver(A.tocsr(), np.asfortranarray(B)) as s:
                s.plan()
                s.factorize()
                x = s.solve()
            return np.asarray(x)
        import pypardiso
        return pypardiso.spsolve(A.tocsr(), np.ascontiguousarray(B))


class NodalSolver(ForwardSolver):
    """P1 core skeleton; subclasses set `name`, `extra_defaults` and implement the assembly."""

    supports_wall = True
    supports_body = True
    extra_defaults = {}
    core_barrier = False        # True: the core's _assemble adds the barrier itself (torch on the GPU)

    @classmethod
    def accepted_options(cls):
        return set(DEFAULTS) | set(cls.extra_defaults)

    def __init__(self, problem, options):
        defaults = {**DEFAULTS, **self.extra_defaults}
        unknown = sorted(set(options) - set(defaults))
        if unknown:
            raise ValueError("unknown %s solver option(s): %s" % (self.name, ", ".join(unknown)))
        super().__init__(problem, {**defaults, **options})
        o = self.options
        if o["order"] != 1:
            raise NotImplementedError("the %s solver implements P1 only (solver_options.order = 1)" % self.name)
        if o["wall_update"] not in ("outer", "potential"):
            raise ValueError("%s solver: wall_update must be 'outer' or 'potential'" % self.name)
        if o["wall_quadrature"] != "nodal":
            raise ValueError("%s solver: only wall_quadrature 'nodal' (the face rule has a negative centre "
                             "weight: indefinite contact tangent)" % self.name)
        if o["slow_ramp"]:
            raise ValueError("%s solver: slow_ramp is not supported (a failed solve fails fast)" % self.name)
        self.qb, self.qw = NODAL_QUAD_B, NODAL_QUAD_W

        # mesh: positively oriented tets, outward faces (face i = surface triangle i)
        X, T, self.Dm, faces, self.area0 = mesh_arrays(problem, self.name)
        self.vol0 = np.linalg.det(self.Dm) / 6.0
        self.X, self.tets, self.nn = X, T, len(X)
        Bi = np.linalg.inv(self.Dm)                              # rows = gradients of N1..N3
        self.Gr = np.concatenate([-Bi.sum(axis=1, keepdims=True), Bi], axis=1)   # (E, 4, 3)
        self.barrier = None
        if o["barrier"] is not None:
            b = dict(o["barrier"])
            unknown = sorted(set(b) - {"phi", "stiffness", "onset"})
            if unknown or "phi" not in b:
                raise ValueError("%s solver: barrier = {phi, stiffness, onset} (got %s)" % (self.name, sorted(b)))
            self.barrier = (float(b["phi"]), float(b.get("stiffness", 1.0)), float(b.get("onset", 0.1)))
            if not (0.0 < self.barrier[0] < 1.0 and self.barrier[1] > 0.0 and 0.0 < self.barrier[2] < 1.0 - self.barrier[0]):
                raise ValueError("%s solver: barrier needs 0 < phi < 1, stiffness > 0, 0 < onset < 1 - phi" % self.name)
        self.ndof = 3 * self.nn
        # the barrier acts on the parenchyma only: not on the structures with a material of their own (model accurate)
        self.barrier_tets = None
        if o.get("structure_materials") and len(problem.tet_label) == len(T):
            self.barrier_tets = np.flatnonzero(~np.isin(np.asarray(problem.tet_label),
                                                        [int(k) for k in o["structure_materials"]]))

        self.faces = faces                                       # face i = surface triangle i

        # clamped nodes (all dofs), free dofs
        self.clamped = np.asarray(problem.clamped_tri, bool)
        fixed_nodes = np.unique(faces[self.clamped])
        fixed = np.zeros(self.ndof, bool)
        fixed[(3 * fixed_nodes[:, None] + np.arange(3)).ravel()] = True
        self.free = np.where(~fixed)[0]
        self.nfree = len(self.free)
        self.dof2free = -np.ones(self.ndof, np.int64)
        self.dof2free[self.free] = np.arange(self.nfree)

        # surface points are mesh nodes
        self.surf_node = np.asarray(problem.surface_nodes, np.int64)
        self.surf_pts = problem.reference
        if np.abs(X[self.surf_node] - self.surf_pts).max() > 1e-9:
            raise RuntimeError("surface points are not volume mesh nodes")
        self.surf_rows = (3 * self.surf_node[:, None] + np.arange(3)).ravel()
        # trees as axial elements on their centrelines (embedded.py): their entries join the sparsity
        self.embedded = None
        if o["embedded"]:
            from ..embedded import segments
            self.embedded = segments(problem, o["embedded"])
            log.info("%s: embedded trees: %s", self.name, self.embedded.describe())
        self._build_sparsity()

        # body force: nodal vector of a unit force per reference volume along the direction of set_body
        self.body_vec = np.zeros(self.ndof)
        self.body = self.body_last = 0.0

        # cavity wall: same data as GetFEMSolver (wallN on the surface nodes, wallG scalar)
        self.wall = None
        if problem.has_wall:
            self.wall = WallDistance(problem.wall_points, problem.wall_tris)
            self.wallN = np.zeros((self.nn, 3))
            self.wallG = np.zeros(self.nn)
        self.wall_outer = self.wall is not None and o["wall_update"] == "outer"
        # wall as a smooth field (wall_update "potential"): nodal force and 3x3 tangent block per
        # surface node, added in _assemble_at; the core's own (linearised) wall term is then off
        self.field = None
        if self.wall is not None and o["wall_update"] == "potential":
            if not problem.has_wall_field:
                raise RuntimeError("%s solver: wall_update 'potential' needs the wall field in problem.npz: run "
                                   "scripts/add_wall_field.py --config <config> (keeps the mesh), or rerun "
                                   "fem_setup with fem_setup.wall.grid_mm set" % self.name)
            self.field = problem.wall_field()
            a = np.zeros(self.nn)
            act = ~self.clamped
            np.add.at(a, faces[act].ravel(), np.repeat(self.area0[act] / 3.0, 3))
            self.field_area = a[self.surf_node]
            self.field_allow = np.asarray(problem.wall_field_allow, float)
            fr = self.dof2free[3 * self.surf_node]                 # a node's 3 dofs are all free or all fixed
            self.field_free = fr >= 0
            base = fr[self.field_free]
            self.field_rows = (base[:, None, None] + np.arange(3)[None, :, None] + np.zeros((1, 1, 3), np.int64)).ravel()
            self.field_cols = (base[:, None, None] + np.arange(3)[None, None, :] + np.zeros((1, 3, 1), np.int64)).ravel()
            self.field_pos = self._csr_pos(self.field_rows, self.field_cols)   # node diagonal blocks: in the sparsity

        self.labels, self.K = None, 0
        self.fq = np.zeros(len(faces))
        self.U, self.q_last, self.nu_last = None, None, None     # last converged state, its q and nu
        self.fq_last = None                                      # face pressures of self.U (any partition)
        # outer wall rounds: the linearisation self.U is in equilibrium with (the fresh one at a
        # settled state is not: restarting from it the rounds can drift, karl04 gap error 0.67 ->
        # 9 mm with an unchanged load), recent converged states' ones for set_state, and the one
        # the next _solve starts from instead of re-linearising
        self._lin_U, self._lin_cache, self._lin_start = None, [], None
        self._worst = -1                                         # surface point of the last round's gap error
        self.Ucur = np.zeros(self.ndof)                          # current Newton state
        self.nu = 0.3
        self.counts = dict(newton_calls=0, newton_iters=0, wall_updates=0, failed_paths=0, jacobians=0,
                           fail_inverted=0, fail_maxit=0, fail_linear=0, fail_nonfinite=0, fail_time=0,
                           fail_unsettled=0, newton_reused=0)
        self._deadline = np.inf
        self.trace = None                                        # list -> per-iteration Newton records
        # assembly_s = core_s (the core's own assembly: torch / Warp compute + copy to the host) + csr_s
        # (sparse tangent from the element blocks, numpy) + wall_field_s (smooth-field wall: grid test,
        # tricubic field, its tangent) + barrier_s (without its csr) + the rest (body force, copies)
        self.times = dict(assembly_s=0.0, core_s=0.0, csr_s=0.0, wall_field_s=0.0, barrier_s=0.0, embedded_s=0.0, linear_s=0.0,
                          assemblies=0, linear_solves=0)

    def _log_setup(self, device, extra=""):
        log.info("%s: %d nodes, %d tets, %d dofs (P1), %d clamped faces, wall %s, device %s, linear solver %s%s",
                 self.name, self.nn, len(self.tets), self.ndof, self.clamped.sum(),
                 ("on (stiffness %g, potential: smooth field, grid %.2f mm, smoothing %.1f mm)"
                  % (self.options["wall_stiffness"], self.field.h, float(self.problem.wall_smoothing_mm))
                  if self.field is not None else
                  "on (stiffness %g, update %s, quadrature %s)" % (self.options["wall_stiffness"], self.options["wall_update"],
                                                                   self.options["wall_quadrature"]))
                 if self.wall else "off", device, self.lin.backend, extra)

    # ---- sparsity of the free-dof tangent (computed once) ----
    def _build_sparsity(self):
        T, Fc = self.tets, self.faces
        ii, jj = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
        a, b = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
        re = np.broadcast_to(3 * T[:, a.ravel()][:, :, None, None] + ii[None, None], (len(T), 16, 3, 3)).ravel()
        ce = np.broadcast_to(3 * T[:, b.ravel()][:, :, None, None] + jj[None, None], (len(T), 16, 3, 3)).ravel()
        r3, c3 = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
        rf = np.broadcast_to(3 * Fc[:, r3.ravel()][:, :, None, None] + ii[None, None], (len(Fc), 9, 3, 3)).ravel()
        cf = np.broadcast_to(3 * Fc[:, c3.ravel()][:, :, None, None] + jj[None, None], (len(Fc), 9, 3, 3)).ravel()
        re, ce = np.r_[re, rf], np.r_[ce, cf]
        n_elem = len(re)
        if self.embedded is not None:                            # the embedded segments' blocks after them
            r_e, c_e = self.embedded.entries()
            re, ce = np.r_[re, r_e], np.r_[ce, c_e]
        fr, fc = self.dof2free[re], self.dof2free[ce]
        keep = (fr >= 0) & (fc >= 0)
        uniq, inv = np.unique(fr[keep] * self.nfree + fc[keep], return_inverse=True)
        self.nnz = len(uniq)
        # pos[k] = place in the CSR values of the k-th element-block entry (Kb then Fb, flattened),
        # nnz for the entries of fixed dofs (summed into a slot that is dropped); the embedded segments'
        # entries in emb_pos (same rule) and, for DeviceTangent.add, emb_keep / emb_pos_kept
        pos = np.full(len(keep), self.nnz, np.int64)
        pos[keep] = inv.ravel()
        self.pos = pos[:n_elem]
        if self.embedded is not None:
            self.emb_pos = pos[n_elem:]
            self.emb_keep = keep[n_elem:]
            self.emb_pos_kept = self.emb_pos[self.emb_keep]
        self.n_tet_vals = 144 * len(T)
        self.indices = (uniq % self.nfree).astype(np.int64)
        self.indptr = np.r_[0, np.cumsum(np.bincount(uniq // self.nfree, minlength=self.nfree))].astype(np.int64)

    def _csr_pos(self, rows, cols):
        """Places in the CSR values of the free-dof entries (rows, cols) (all in the sparsity)."""
        nnz_rows = np.repeat(np.arange(self.nfree, dtype=np.int64), np.diff(self.indptr))
        keys = nnz_rows * self.nfree + self.indices             # sorted: rows ascending, columns sorted
        want = np.asarray(rows, np.int64) * self.nfree + np.asarray(cols, np.int64)
        p = np.searchsorted(keys, want)
        if np.any(p >= self.nnz) or np.any(keys[np.minimum(p, self.nnz - 1)] != want):
            raise RuntimeError("%s: tangent entries outside the sparsity" % self.name)
        return p

    def _csr(self, Kb, Fb):
        """Free-dof tangent from the element blocks: Kb (n_tets, 4, 4, 3, 3) with
        Kb[t, a, b, i, j] = dR[node a, i] / dU[node b, j], and Fb (n_faces, 3, 3, 3, 3) the same
        for the face nodes (pressure + wall). Flattened arrays in this order are accepted too."""
        t0 = time.time()
        vals = np.r_[np.asarray(Kb).ravel(), np.asarray(Fb).ravel()]
        A = sp.csr_matrix((np.bincount(self.pos, weights=vals, minlength=self.nnz + 1)[:self.nnz], self.indices,
                           self.indptr), shape=(self.nfree, self.nfree))
        self.times["csr_s"] += time.time() - t0
        return A

    def _add_tet_blocks(self, A, tets, Kb):
        """A += the tangent blocks Kb (n, 4, 4, 3, 3) of the tets `tets` (indices), in place."""
        t0 = time.time()
        pos = self.pos[:self.n_tet_vals].reshape(-1, 144)[tets].ravel()
        if sp.issparse(A):
            A.data += np.bincount(pos, weights=np.asarray(Kb).ravel(), minlength=self.nnz + 1)[:self.nnz]
        else:
            A.add(pos, Kb)
        self.times["csr_s"] += time.time() - t0

    # ---- what a core implements ----
    def _assemble(self, U, compute_K, pressure=True, wall=True):
        """(R over all dofs, tangent on the free dofs (_csr) or None); (None, None) if a tet
        inverts or R is not finite. Pressures: self.fq per face; wall: self.wallN / self.wallG."""
        raise NotImplementedError

    def _dfint_dnu(self, U):
        """d f_int / d nu at U (all dofs)."""
        raise NotImplementedError

    def _linsolve(self, A, B):
        t0 = time.time()
        try:
            return np.asarray(self.lin.solve(A, B))
        finally:
            self.times["linear_s"] += time.time() - t0
            self.times["linear_solves"] += 1

    def _factorize(self, A):
        """lin.factorize timed as a linear solve (newton_reuse): a function B -> A^-1 B."""
        t0 = time.time()
        try:
            solve = self.lin.factorize(A)
        finally:
            self.times["linear_s"] += time.time() - t0
            self.times["linear_solves"] += 1

        def timed(B):
            t1 = time.time()
            try:
                return np.asarray(solve(B))
            finally:
                self.times["linear_s"] += time.time() - t1
        return timed

    # ---- model per clustering level ----
    def set_regions(self, labels, n_regions):
        self.labels = np.asarray(labels)
        self.K = n_regions
        self.q_last = None                                       # q of another partition

    def _face_q(self, q):
        """Pressure per face (sign included) for region pressures q."""
        m = self.labels >= 0
        fq = np.zeros(len(self.faces))
        fq[m] = self.options["pressure_sign"] * np.asarray(q, float)[self.labels[m]]
        return fq

    def _set_q(self, q):
        self.fq = self._face_q(q)

    def set_body(self, direction):
        """Direction (3,) of the body force (not normalised: its length scales `body` of solve)."""
        d = np.asarray(direction, float).reshape(3)
        f = np.zeros((self.nn, 3))
        np.add.at(f, self.tets.ravel(), np.repeat(self.vol0 / 4.0, 4)[:, None] * d)
        self.body_vec = f.ravel()
        self.q_last = None

    def _set_fq(self, f):
        """Current load: face pressures, then the body force magnitude (the load path's vector)."""
        f = np.asarray(f, float)
        self.fq, self.body = f[:-1], float(f[-1])

    def _fail(self, reason):
        self.counts["fail_" + reason] += 1
        if self.trace is not None:
            self.trace.append(dict(event="fail", reason=reason))
        return False

    def _record(self, it, U, res, crit, alpha, n_ls):
        """Trace one Newton iteration: residual, step, and the contact state of the surface points."""
        rec = dict(event="iter", it=it, res=res, crit=crit, alpha=alpha, n_ls=n_ls,
                   max_u=float(np.linalg.norm(U.reshape(-1, 3), axis=1).max()))
        if self.wall is not None:
            Us = U.reshape(-1, 3)[self.surf_node]
            if self.field is not None:
                g = self.field(self.surf_pts + Us, derivatives=0) - self.field_allow
            else:
                g = np.einsum("ij,ij->i", Us, self.wallN[self.surf_node]) - self.wallG[self.surf_node]
            rec.update(n_contact=int((g > 0).sum()), max_gap=float(g.max()))
        self.trace.append(rec)

    def _newton(self):
        """GetFEM classical Newton with the simplest line search on self.Ucur; True if converged."""
        o = self.options
        if time.time() > self._deadline:
            return self._fail("time")
        self.counts["newton_calls"] += 1
        f = self.free
        U = self.Ucur
        R, A = self._assemble_at(U, True)
        if R is None:
            return self._fail("inverted")
        res = np.abs(R[f]).sum()
        crit, it = res, 0
        reuse, cap = float(o["newton_reuse"] or 0.0), int(o["newton_reuse_max"] or 0)
        lu, n_reused = None, 0                                   # modified Newton (newton_reuse)
        if self.trace is not None:
            self._record(it, U, res, crit, None, 0)
        try:
            while True:
                if crit <= o["newton_tol"]:
                    self.Ucur = U
                    return True
                if it >= o["newton_maxit"]:
                    return self._fail("maxit")
                if time.time() > self._deadline:
                    return self._fail("time")
                try:
                    if reuse:
                        if lu is None:
                            lu = self._factorize(A)
                        dx = lu(-R[f]).ravel()
                    else:
                        dx = self._linsolve(A, -R[f]).ravel()
                except Exception:
                    return self._fail("linear")
                alpha, n_ls = 1.0, 0
                while True:                                      # simplest line search
                    n_ls += 1
                    conv_alpha = alpha
                    Ut = U.copy()
                    Ut[f] += alpha * dx
                    Rt, _ = self._assemble_at(Ut, False)
                    rt = np.abs(Rt[f]).sum() if Rt is not None else np.inf
                    if (n_ls <= 1 and rt < res) or rt <= LS_MAX_RATIO * res or conv_alpha <= LS_MIN_ALPHA:
                        break
                    alpha *= LS_MULT
                if not np.isfinite(rt):
                    return self._fail("inverted" if Rt is None else "nonfinite")
                U, it = Ut, it + 1
                if reuse and conv_alpha == 1.0 and rt < reuse * res and (not cap or n_reused < cap):
                    R, n_reused = Rt, n_reused + 1                # good full step: keep the factorisation
                    self.counts["newton_reused"] += 1
                else:
                    lu, n_reused = None, 0
                    R, A = self._assemble_at(U, True)
                if R is None:
                    return self._fail("inverted")
                res = np.abs(R[f]).sum()
                crit = min(res, np.abs(dx).sum() / max(1e-25, np.abs(U).sum()))
                if self.trace is not None:
                    self._record(it, U, res, crit, alpha, n_ls)
        finally:
            self.counts["newton_iters"] += it

    def _assemble_at(self, U, compute_K):
        """_assemble, plus the body force and the wall as a smooth field (potential)."""
        t0 = time.time()
        tm = self.times
        try:
            if self.field is not None:
                t1 = time.time()
                inside = self.field.inside(self.surf_pts + U.reshape(-1, 3)[self.surf_node]).all()
                tm["wall_field_s"] += time.time() - t1
                if not inside:
                    return None, None                            # a trial step left the grid: rejected
            t1, c1 = time.time(), tm["csr_s"]
            R, A = self._assemble(U, compute_K, wall=self.field is None)
            tm["core_s"] += time.time() - t1 - (tm["csr_s"] - c1)
            t1, c1 = time.time(), tm["csr_s"]
            if self.barrier is not None and R is not None and not self.core_barrier:
                _, e, act, fb, Kb = self._barrier(U, compute_K)
                if e is None:
                    tm["barrier_s"] += time.time() - t1
                    return None, None                            # J <= phi: rejected like an inverted tet
                R = R.copy()
                R2, idx = R.reshape(-1, 3), self.tets[act].ravel()
                for k in range(3):
                    R2[:, k] += np.bincount(idx, weights=fb[..., k].ravel(), minlength=self.nn)
                if A is not None and len(act):
                    self._add_tet_blocks(A, act, Kb)             # into the core's tangent, in place
            tm["barrier_s"] += time.time() - t1 - (tm["csr_s"] - c1)
            if self.body != 0.0 and R is not None:
                R = R - self.body * self.body_vec
            t1 = time.time()
            if self.field is not None and R is not None:
                f, H = self._field_wall(U, compute_K)
                R = R.copy()
                R[self.surf_rows] += f.ravel()
                if A is not None:                                # node diagonal blocks, in place
                    if sp.issparse(A):
                        A.data[self.field_pos] += H[self.field_free].ravel()
                    else:
                        A.add(self.field_pos, H[self.field_free])
                tm["wall_field_s"] += time.time() - t1
            if self.embedded is not None and R is not None:
                t1 = time.time()
                f, H, _ = self.embedded.terms(self.X + U.reshape(-1, 3), A is not None)
                if f is None:
                    tm["embedded_s"] += time.time() - t1
                    return None, None                            # a segment collapsed to a point: rejected
                R = R + f.ravel()
                if A is not None:
                    if sp.issparse(A):
                        A.data += np.bincount(self.emb_pos, weights=H.ravel(), minlength=self.nnz + 1)[:self.nnz]
                    else:
                        A.add(self.emb_pos_kept, H.ravel()[self.emb_keep])
                tm["embedded_s"] += time.time() - t1
            return R, A
        finally:
            self.times["assembly_s"] += time.time() - t0
            self.times["assemblies"] += 1

    def _barrier(self, U, compute_K):
        """barrier_active at the state U (self.barrier set): J, energy, active tets, their forces and blocks."""
        phi, kappa, onset = self.barrier
        F = np.eye(3) + np.einsum("eai,eaj->eij", U.reshape(-1, 3)[self.tets], self.Gr)
        if self.barrier_tets is None:
            return barrier_active(F, self.Gr, self.vol0, phi, kappa, onset, compute_K)
        b = self.barrier_tets                                    # the parenchyma only (model accurate)
        J, e, act, f, K = barrier_active(F[b], self.Gr[b], self.vol0[b], phi, kappa, onset, compute_K)
        if e is None:
            return J, None, None, None, None
        ea = np.zeros(len(self.tets))
        ea[b] = e
        return J, ea, b[act], f, K

    def barrier_report(self, U=None):
        """Volume ratio of the tets at U (default: the last converged state) against the barrier:
        {phi, onset, J_min, J_volume_mean, tets_active (J < J_on), volume_fraction_active}."""
        U = self.U if U is None else np.asarray(U, float)
        if U is None:
            return None
        F = np.eye(3) + np.einsum("eai,eaj->eij", U.reshape(-1, 3)[self.tets], self.Gr)
        J = np.linalg.det(F)
        out = dict(J_min=float(J.min()), J_volume_mean=float((J * self.vol0).sum() / self.vol0.sum()))
        if self.barrier is not None:
            phi, _, onset = self.barrier
            act = J < phi + onset
            out.update(phi=phi, onset=onset, tets_active=int(act.sum()),
                       volume_fraction_active=float(self.vol0[act].sum() / self.vol0.sum()))
        return out

    def embedded_report(self, U=None):
        """Per embedded tree at U (default: the last converged state): segments, length, E ratio and the
        stretch of its segments (min, length-weighted median, max); None without embedded trees."""
        U = self.U if U is None else np.asarray(U, float)
        if self.embedded is None or U is None:
            return None
        return self.embedded.report(self.X + U.reshape(-1, 3))

    def _field_wall(self, U, compute_K):
        """Wall as a smooth field: force (N, 3) and tangent blocks (N, 3, 3) of the surface nodes."""
        x = self.surf_pts + U.reshape(-1, 3)[self.surf_node]
        o = self.options
        if not compute_K:
            phi, grad = self.field(x, derivatives=1)
            w, _ = penalty(phi - self.field_allow, o["wall_stiffness"], o["wall_eps"])
            return (self.field_area * w)[:, None] * grad, None
        phi, grad, hess = self.field(x)
        w, dw = penalty(phi - self.field_allow, o["wall_stiffness"], o["wall_eps"])
        a = self.field_area
        H = (a * dw)[:, None, None] * grad[:, :, None] * grad[:, None, :] + (a * w)[:, None, None] * hess
        return (a * w)[:, None] * grad, H

    def _update_wall(self, U=None):
        """Linearise the wall at U (default: the current state); returns how far the previous
        linearisation was from the true gap near the wall [mm] (common.wall_gap_change). At the
        linearisation point g = u.wallN - wallG = signed distance - allowed margin."""
        Us = (self.Ucur if U is None else U).reshape(-1, 3)[self.surf_node]
        phi, n = self.wall(self.surf_pts + Us)
        allow = self.problem.wall_allow
        change, self._worst = wall_gap_change(Us, self.wallN[self.surf_node], self.wallG[self.surf_node], phi,
                                              allow, return_index=True)     # worst surface point
        self.counts["wall_updates"] += 1
        self.wallN[self.surf_node] = n
        self.wallG[self.surf_node] = np.einsum("ij,ij->i", n, Us) - phi + allow
        return change

    def _solve(self):
        """Newton; with a wall, alternated with the wall re-linearisation until the gap settles."""
        if not self.wall_outer:
            return self._newton()
        if self._lin_start is not None:                          # warm start: the start state's own
            self._put_lin(self._lin_start)                       # linearisation, so an unchanged load
            self._lin_start = None                               # returns that state at once
        else:
            self._update_wall()
        for _ in range(self.options["wall_max_updates"]):
            if not self._newton():
                return False
            prev = self._get_lin()
            change = self._update_wall()
            if self.trace is not None:
                self.trace.append(dict(event="wall", change=change, worst=self._worst))
            if change < self.options["wall_settle_mm"]:
                self._put_lin(prev)                              # the one this state is in equilibrium
                return True                                      # with (also for the Jacobian)
        # not settled: the state may have slid through the linearised wall (karl04: up to 98 mm)
        return self._fail("unsettled")

    def _get_lin(self):
        return self.wallN[self.surf_node].copy(), self.wallG[self.surf_node].copy()

    def _put_lin(self, lin):
        self.wallN[self.surf_node], self.wallG[self.surf_node] = lin[0], lin[1]

    def _path(self, U0, f0, f, n, lin0=None):
        """n sub-steps from state (U0, face pressures f0) to face pressures f; True if all converged.
        lin0: the wall linearisation U0 is in equilibrium with (first sub-step starts from it)."""
        self.Ucur = np.array(U0, dtype=float)
        self._lin_start = lin0
        for s in range(1, n + 1):
            self._set_fq(f0 + (f - f0) * s / n)
            if self.trace is not None:
                self.trace.append(dict(event="step", step=s, of=n))
            if not self._solve():
                self.counts["failed_paths"] += 1
                return False
        return True

    def _adaptive(self, U0, f0, f, n, lin0=None):
        """adaptive_path from state (U0, face pressures f0) to f, first step 1/n of the path.
        lin0: the wall linearisation U0 is in equilibrium with (steps from U0 start from it)."""
        self.Ucur = np.array(U0, dtype=float)
        start = self.Ucur.copy()
        self._lin_start = lin0

        def set_state(U):
            self.Ucur = U
            if lin0 is not None and np.array_equal(U, start):
                self._lin_start = lin0

        def on_step(s, h):
            if self.trace is not None:
                self.trace.append(dict(event="step", at=s, size=h))

        ok = adaptive_path(lambda: self.Ucur.copy(), set_state, self._set_fq, self._solve, f0, f, 1.0 / n,
                           self.options["min_load_step"], on_step)
        if not ok:
            self.counts["failed_paths"] += 1
        return ok

    def _full(self, q, nu, body):
        """The load path runs on the face pressures, so a warm start works across partitions
        (new level) and from a state given with its load (set_state)."""
        self.nu = nu
        o = self.options
        self._deadline = time.time() + (o["max_solve_s"] or np.inf)
        f = np.r_[self._face_q(q), body]
        f0 = f if self.fq_last is None else np.r_[self.fq_last, self.body_last]
        sub = self.fq_last is not None and o["warm_substeps"]
        path = self._adaptive if o["adaptive_steps"] else self._path
        for warm, n in ramps(o["load_steps"], self.U is not None, sub, False, o["adaptive_steps"]):
            if self.trace is not None:
                self.trace.append(dict(event="path", warm=warm, steps=n))
            ok = path(self.U if warm else np.zeros(self.ndof), f0 if warm else np.zeros_like(f), f, n,
                      self._lin_U if warm else None)
            self._lin_start = None
            if ok:
                return self.Ucur.copy()
        return None

    def solve(self, q, nu, body=0.0):
        q = np.asarray(q, float)
        U = self._full(q, float(nu), float(body))
        if U is None:
            return None
        self.U, self.q_last, self.nu_last, self.fq_last = U, q.copy(), float(nu), self.fq.copy()
        self.body_last = float(body)
        self._lin_U = None
        if self.wall_outer:
            self._lin_U = self._get_lin()
            self._lin_cache = (self._lin_cache + [(U.copy(), self._lin_U)])[-256:]
        return U.reshape(-1, 3)[self.surf_node].copy()

    def jacobian(self, q, nu, with_nu=False, with_body=False):
        """dU/dp = -K_t^-1 dR/dp at the converged state, one factorisation for all columns.
        dR/dq_k = pressure_sign * (current area vector / 3) on the nodes of region k;
        dR/dnu = d f_int / d nu (_dfint_dnu).
        With a wall, wallN / wallG are held fixed (Gauss-Newton Jacobian, as GetFEMSolver); with
        the wall as a smooth field (potential) its tangent is part of K_t and the Jacobian is exact."""
        q, nu = np.asarray(q, float), float(nu)
        if self.U is None or self.q_last is None or not np.array_equal(q, self.q_last) or nu != self.nu_last:
            return None
        self.nu = nu
        self._set_q(q)
        self.body = self.body_last
        R, A = self._assemble_at(self.U, True)
        if A is None:
            return None
        x = self.X + self.U.reshape(-1, 3)
        Fc = self.faces
        Avec = 0.5 * np.cross(x[Fc[:, 1]] - x[Fc[:, 0]], x[Fc[:, 2]] - x[Fc[:, 0]]) / 3.0
        G = np.zeros((self.nn, 3, self.K))
        m = self.labels >= 0
        for r in range(3):
            np.add.at(G, (Fc[m, r], slice(None), self.labels[m]), self.options["pressure_sign"] * Avec[m])
        cols = [G.reshape(self.ndof, self.K)]
        if with_nu:
            cols.append(np.asarray(self._dfint_dnu(self.U))[:, None])
        if with_body:                                            # dR / d body = -body_vec
            cols.append(-self.body_vec[:, None])
        B = np.hstack(cols)[self.free]
        dU = np.zeros((self.ndof, B.shape[1]))
        dU[self.free] = -self._linsolve(A, B).reshape(self.nfree, -1)
        self.counts["jacobians"] += 1
        return dU[self.surf_rows]

    def stats(self):
        """Counters, and the time spent in assembly / linear solves (where a run's time goes: the
        assembly is what a GPU or float32 speeds up, the sparse direct solve stays on the host)."""
        out = {**self.counts, **{k: round(v, 3) if isinstance(v, float) else v for k, v in self.times.items()}}
        lin = getattr(self, "lin", None)
        if lin is not None:
            out["linear_fallbacks"] = lin.fallbacks          # superlu_sym redone by plain SuperLU
        return out

    def get_state(self):
        return None if self.U is None else self.U.copy()

    def set_state(self, state, load=None, body=0.0):
        self.U = None if state is None else np.asarray(state, dtype=float).copy()
        self.body_last = float(body)
        self.q_last = self.nu_last = None
        self._lin_U = None                                       # known only for a recent converged state
        if self.U is not None:
            self._lin_U = next((lin for Uc, lin in reversed(self._lin_cache) if np.array_equal(Uc, self.U)), None)
        self.fq_last = None
        if self.U is not None and load is not None:
            self.fq_last = np.where(self.clamped, 0.0, self.options["pressure_sign"] * np.nan_to_num(
                np.asarray(load, float)))

    def reset(self):
        self.U, self.q_last, self.nu_last, self.fq_last = None, None, None, None
        self.body_last = 0.0
        self._lin_U, self._lin_cache, self._lin_start = None, [], None

    def export_volume(self, path, state):
        from ... import vtk_mesh as vm
        U = np.asarray(state, float).reshape(-1, 3)
        F = np.eye(3) + np.einsum("eai,eaj->eij", U[self.tets], self.Gr)
        g = vm.tet_grid(self.X, self.tets, {"Displacement": U},
                        cell_data={"VolumeRatio": np.linalg.det(F)})   # J; density = reference density / J
        vm.write_grid(g, path, binary=False)
