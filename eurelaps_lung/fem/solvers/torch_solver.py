"""PyTorch core: same physics, options and load path as GetFEMSolver / WarpSolver (P1), with the
material given only as a strain-energy density (materials.py): stress and tangent come from
automatic differentiation (torch.func), so a new material needs no derivation.

Residual, Newton, load path, wall rounds, linear solvers and Jacobian: nodal.py (shared with the
Warp core); options documented there, plus
  device           None (the standard) | "cpu" | "cuda" | "cuda:N" | "mps" (Apple GPU, float32)
  dtype            None (the standard) | "float64" | "float32": precision of the assembly only; Newton,
                   the wall field, the barrier, the body force and the sparse solve stay float64 on
                   the host (mixed precision). The choice of both, and the newton_tol floor of a
                   float32 assembly: device.py (resolve_torch)
  material         name in materials.MATERIALS (default "neo_hookean" = GetFEM / Warp)
  material_params  dict of the material's fixed parameters (e.g. {"c01_fraction": 0.3})
  structure_materials   {label: {material, material_params, E_ratio, nu}}: the tetrahedra with that
                   problem.tet_label (structures with a material of their own, fem/structures.py) take that material, E_ratio times
                   stiffer than the parenchyma (E = 1) and with a fixed nu; the others are parenchyma
  structure_fraction    None, or {"voxel_mm": v, "structures": {name: {"file": closed surface, "E_ratio": r}}}:
                   representation "fraction" on a mesh without the structures: every tetrahedron's stress
                   and tangent times 1 + sum (r - 1) phi, phi = the share of its volume in the structure
                   (structure_grid.fraction_scale); the parenchyma's material and nu everywhere
  device_tangent   True (default): on cuda in float64 with cuDSS, the tangent is assembled and solved on
                   the GPU (DeviceTangent: one cuDSS analysis per run) and the barrier computed there;
                   False: the host path (element blocks copied to the host, scipy CSR, the barrier in
                   numpy, a new cuDSS analysis per solve), as before 2026-12-10. Same results to rounding

TorchFEM is the assembly alone, on any device and dtype and differentiable with respect to U:
e.g. the residual of a GNN prediction as a physics loss (no linear solve, float32 / mps fine).
"""

import functools
import logging
import time

import numpy as np
import torch
from torch.func import grad, hessian, jacfwd, jacrev, jvp, vmap

from .materials import MATERIALS, det3
from .device import resolve_torch
from .nodal import LinearSolver, NodalSolver

log = logging.getLogger(__name__)


DTYPES = {"float64": torch.float64, "float32": torch.float32}


def _host(t):
    """Tensor -> float64 numpy array on the host (no copy when it is already float64 on the cpu): the
    Newton and the linear solve accumulate in float64 whatever the assembly's precision."""
    return np.asarray(t.detach().cpu().numpy(), dtype=np.float64)


def get_material(name, params=None):
    if name not in MATERIALS:
        raise ValueError("unknown material '%s' (available: %s)" % (name, ", ".join(MATERIALS)))
    return functools.partial(MATERIALS[name], **(params or {}))


def _skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1),
                        torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


class TorchFEM:
    """P1 hyperelastic assembly on a fixed tetrahedral mesh (no boundary conditions, no wall).

    nodes (N, 3), tets (E, 4) positively oriented, faces (F, 3) outward; U (N, 3) displacement
    tensor. residual(U, fq, nu) = f_int + follower pressure forces, (N, 3), differentiable."""

    def __init__(self, nodes, tets, faces, material="neo_hookean", material_params=None,
                 device="cpu", dtype=torch.float64, groups=None, tet_scale=None):
        """groups: None (every tet parenchyma), or [(tet indices, material, params, E_ratio, nu)] covering
        every tet once, nu None = the parenchyma's (the solve's nu). tet_scale: None, or (E,) factors of
        every tet's stress and tangent (representation "fraction": 1 + sum (E_ratio - 1) phi)."""
        self.device, self.dtype = torch.device(device), dtype
        self.np_dtype = np.float64 if dtype == torch.float64 else np.float32
        self._warned = set()
        t = functools.partial(torch.as_tensor, device=self.device)
        X = np.asarray(nodes, float)
        T = np.asarray(tets, np.int64)
        Dm = np.stack([X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]], X[T[:, 3]] - X[T[:, 0]]], axis=2)
        Bi = np.linalg.inv(Dm)                                  # rows = gradients of N1..N3
        Gr = np.concatenate([-Bi.sum(axis=1, keepdims=True), Bi], axis=1)   # (E, 4, 3), N0 = 1 - N1 - N2 - N3
        # X enters only through differences (pressure areas): below float64 it is stored relative to
        # its centre, so that LPS coordinates of ~300 mm do not cost their rounding on the face edges
        Xs = X if dtype == torch.float64 else X - X.mean(axis=0)
        self.X = self.tensor(Xs)
        self.T = t(T)
        self.faces = t(np.asarray(faces, np.int64))
        self.G = self.tensor(Gr)
        self.V = self.tensor(np.linalg.det(Dm) / 6.0)
        self.nn = len(X)
        self.W = get_material(material, material_params)
        if groups is None:
            groups = [(np.arange(len(T)), material, material_params, 1.0, None)]
        # per group: dW/dF, d2W/dF2, d(dW/dF)/dnu. The tangent in float64 is forward over reverse
        # (validated, results unchanged); below float64 hessian (jacfwd(grad(W)) made float64 from
        # float32 with Python constants in W, server 2026-12-09; mps has no float64)
        self.groups = []
        for idx, mat, params, ratio, gnu in groups:
            W = get_material(mat, params)
            C = jacfwd(grad(W)) if dtype == torch.float64 else hessian(W)
            self.groups.append((t(np.asarray(idx, np.int64)), vmap(grad(W), in_dims=(0, None)), vmap(C, in_dims=(0, None)),
                                vmap(jacrev(grad(W), argnums=1), in_dims=(0, None)), float(ratio), gnu))
        self.ne = len(T)
        self.scale = None if tet_scale is None else self.tensor(np.asarray(tet_scale, float))

    _WHAT = ("stress P", "tangent dP/dF", "dP/dnu")

    def _per_group(self, which, F, nu):
        """dW/dF (which 0), d2W/dF2 (1) or d(dW/dF)/dnu (2) of every tet, each with its group's
        material; a group with a nu of its own has no derivative with respect to the parenchyma's."""
        out = None
        for idx, P, C, dN, ratio, gnu in self.groups:
            Fi = F[idx] if len(self.groups) > 1 else F
            if which == 2 and gnu is not None:
                v = torch.zeros(Fi.shape, dtype=self.dtype, device=self.device)
            else:
                v = self._typed((P, C, dN)[which](Fi, nu if gnu is None else self.tensor(gnu)), self._WHAT[which], F)
            v = v * ratio if ratio != 1.0 else v
            if self.scale is not None:
                s = self.scale[idx] if len(self.groups) > 1 else self.scale
                v = v * s.reshape((-1,) + (1,) * (v.dim() - 1))
            if len(self.groups) == 1:
                return v
            if out is None:
                out = torch.zeros((self.ne,) + tuple(v.shape[1:]), dtype=v.dtype, device=self.device)
            out = out.index_copy(0, idx, v)
        return out

    def _typed(self, t, what, F):
        """t in the assembly's dtype: torch.func can return float64 from a float32 F (seen on the
        server with jacfwd, 2026-12-09); reported once, then cast."""
        if t.dtype != self.dtype:
            if what not in self._warned:
                self._warned.add(what)
                log.warning("torch assembly: %s came out %s from F %s (assembly %s): cast", what, t.dtype,
                            F.dtype, self.dtype)
            t = t.to(self.dtype)
        return t

    def tensor(self, a):
        if isinstance(a, torch.Tensor):
            return a.to(dtype=self.dtype, device=self.device)
        # cast on the host first: mps has no float64, so a float64 array cannot be sent there as is
        return torch.as_tensor(np.asarray(a, dtype=self.np_dtype), device=self.device)

    def deformation_gradient(self, U):
        """F (E, 3, 3) and J (E,)."""
        F = torch.eye(3, dtype=self.dtype, device=self.device) + torch.einsum("eai,eaj->eij", U[self.T], self.G)
        return F, vmap(det3)(F)

    def _scatter(self, idx, vals):
        return torch.zeros(self.nn, 3, dtype=vals.dtype, device=self.device).index_add_(
            0, idx.reshape(-1), vals.reshape(-1, 3))

    def internal_forces(self, U, nu, F=None):
        """f_int (N, 3) = sum_e V_e P_e grad N_a."""
        if F is None:
            F, _ = self.deformation_gradient(U)
        P = self._per_group(0, F, self.tensor(nu))
        return self._scatter(self.T, self.V[:, None, None] * torch.einsum("eij,eaj->eai", P, self.G))

    def pressure_forces(self, U, fq):
        """fq (F,) pressure per face (sign included): fq/3 * current area vector on each face node."""
        x = (self.X + U)[self.faces]
        A = 0.5 * torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], dim=-1)
        w = (self.tensor(fq) / 3.0)[:, None, None]
        return self._scatter(self.faces, (w * A[:, None, :]).expand(-1, 3, -1))

    def internal_forces_dnu(self, U, nu):
        """d f_int / d nu (N, 3) by reverse mode per element (keeps the dtype; see self._C)."""
        F, _ = self.deformation_gradient(U)
        dP = self._per_group(2, F, self.tensor(nu))
        return self._scatter(self.T, self.V[:, None, None] * torch.einsum("eij,eaj->eai", dP, self.G))

    def residual(self, U, fq, nu):
        return self.internal_forces(U, nu) + self.pressure_forces(U, fq)

    # ---- tangent blocks (solver use) ----
    def elastic_blocks(self, F, nu):
        """Kb (E, 4, 4, 3, 3): V sum_jl dP_ij/dF_kl gradN_a,j gradN_b,l."""
        C = self._per_group(1, F, self.tensor(nu))
        return self.V[:, None, None, None, None] * torch.einsum("eijkl,eaj,ebl->eabik", C, self.G, self.G)

    def barrier(self, F, J, phi, kappa, onset, compute_K, tets=None):
        """nodal.barrier_active on the device (same closed form): nodal forces (N, 3) or None, the
        active tets (A,), their tangent blocks (A, 4, 4, 3, 3) or None. tets: the tets it acts on
        (indices; None = all). J > phi is checked by the caller."""
        s = (phi + onset - J).clamp(min=0.0)
        act = torch.nonzero(s > 0.0).squeeze(1) if tets is None else tets[s[tets] > 0.0]
        if act.numel() == 0:
            return None, act, None
        H = torch.linalg.inv(F[act]).transpose(1, 2)
        h = torch.einsum("eij,eaj->eai", H, self.G[act])                  # (A, 4, 3)
        w = self.V[act] * kappa
        Ja, sa = J[act], s[act]
        da = Ja - phi
        b1 = -3.0 * sa ** 2 / da - sa ** 3 / da ** 2
        f = self._scatter(self.T[act], (w * b1 * Ja)[:, None, None] * h)
        K = None
        if compute_K:
            b2 = 6.0 * sa / da + 6.0 * sa ** 2 / da ** 2 + 2.0 * sa ** 3 / da ** 3
            c1 = w * (b2 * Ja ** 2 + b1 * Ja)
            c2 = w * b1 * Ja
            K = (c1[:, None, None, None, None] * torch.einsum("eai,ebk->eabik", h, h)
                 - c2[:, None, None, None, None] * torch.einsum("ebi,eak->eabik", h, h))
        return f, act, K

    def pressure_blocks(self, U, fq):
        """(F, 3, 3, 3, 3): d(force on node r)/d(x of node s), the same for the three r."""
        x = (self.X + U)[self.faces]
        w = (self.tensor(fq) / 3.0)[:, None, None]
        S = torch.stack([_skew(0.5 * (x[:, 2] - x[:, 1])), _skew(0.5 * (x[:, 0] - x[:, 2])),
                         _skew(0.5 * (x[:, 1] - x[:, 0]))], 1) * w[..., None]       # (F, s, 3, 3)
        return S[:, None].expand(-1, 3, -1, -1, -1)


class DeviceTangent:
    """The free-dof tangent kept on the GPU (torch core, cuda, float64, cuDSS), what the Newton gets
    as A instead of a scipy matrix: its CSR values are assembled there from the element blocks (the
    sparsity and the places of the block entries, NodalSolver.pos, are sent once) and it is solved
    there by cuDSS (nvmath). The sparsity never changes, so one cuDSS analysis (reordering, symbolic
    factorisation) serves the whole run; a factorisation is redone only when the values changed
    (`version`), so newton_reuse keeps it. Only the residual, the right-hand sides and the solution
    cross to the host (before: the element blocks, ~0.5 GB per assembly at 450 k tets, and a new
    cuDSS analysis at every solve).

    A solve on the kept analysis is checked (backward error |A x - b| / (|A| |x| + |b|) < CHECK, inf
    norms); if it fails, or nvmath refuses the reuse, it is redone by a one-shot cuDSS solve (analysis
    + factorisation, as before; counted in linear_fallbacks) and the run continues one-shot. Many right-hand sides (the fit Jacobian): one-shot."""

    CHECK = 1e-10

    def __init__(self, solver, device):
        import warnings
        s = solver
        self.lin, self.device = s.lin, device
        self.nfree, self.nnz, self.shape = s.nfree, s.nnz, (s.nfree, s.nfree)
        self.indices, self.indptr = s.indices, s.indptr
        idx = torch.int32 if s.nnz < 2 ** 31 - 1 else torch.int64
        self.pos_t = torch.as_tensor(s.pos[:s.n_tet_vals], dtype=idx, device=device)
        self.pos_f = torch.as_tensor(s.pos[s.n_tet_vals:], dtype=idx, device=device)
        self.buf = torch.zeros(s.nnz + 1, dtype=torch.float64, device=device)      # last slot: fixed dofs
        self.values = torch.zeros(s.nnz, dtype=torch.float64, device=device)
        crow = torch.as_tensor(s.indptr, dtype=torch.int32, device=device)
        col = torch.as_tensor(s.indices, dtype=torch.int32, device=device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                     # "sparse CSR support is in beta"
            self.A = torch.sparse_csr_tensor(crow, col, self.values, size=self.shape, check_invariants=False)
        self.row = torch.repeat_interleave(torch.arange(s.nfree, device=device), crow[1:].long() - crow[:-1].long())
        self.col = col.long()
        self.version, self._factored, self._solver, self._b = 0, -1, None, None
        self.reuse = True                                       # False after a failed reuse: one-shot

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def assemble(self, Kb, Fb):
        """Values from the element blocks Kb (E, 4, 4, 3, 3) and Fb (F, 3, 3, 3, 3) (device tensors)."""
        self.buf.zero_()
        self.buf.index_add_(0, self.pos_t, Kb.reshape(-1))
        if Fb is not None:
            self.buf.index_add_(0, self.pos_f, Fb.reshape(-1))
        self.values.copy_(self.buf[:self.nnz])
        self.version += 1
        return self

    def add(self, pos, vals):
        """values[pos] += vals (pos into the CSR values, numpy or tensor; repeated places add up)."""
        p = torch.as_tensor(np.asarray(pos), dtype=torch.int64, device=self.device)
        v = vals.reshape(-1).to(torch.float64) if isinstance(vals, torch.Tensor) else \
            torch.as_tensor(np.asarray(vals, dtype=np.float64).ravel(), device=self.device)
        self.values.index_add_(0, p, v)
        self.version += 1

    def to_scipy(self):
        import scipy.sparse as sp
        return sp.csr_matrix((self.values.cpu().numpy(), self.indices, self.indptr), shape=self.shape)

    def _rhs(self, B):
        B = np.asarray(B, dtype=np.float64)
        if B.ndim == 1:
            return torch.as_tensor(B, device=self.device)
        bt = torch.as_tensor(np.ascontiguousarray(B.T), device=self.device)   # column-major (n, k) for cuDSS
        return bt.T

    def solve(self, B):
        """A^-1 B (vector or matrix), numpy in and out."""
        b = self._rhs(B)
        if b.ndim == 1 and self.reuse:
            try:
                x = self._kept(b)
                r = torch.zeros_like(b).index_add_(0, self.row, self.values * x[self.col]) - b
                a_inf = torch.zeros_like(b).index_add_(0, self.row, self.values.abs()).max()
                scale = a_inf * x.abs().max() + b.abs().max()      # normwise backward error, inf norms
                rel = float(r.abs().max() / max(float(scale), 1e-300))
                if np.isfinite(rel) and rel < self.CHECK:
                    return x.cpu().numpy()
                log.warning("cuDSS with the kept analysis: residual %.1e > %.0e: one-shot solves from now on",
                            rel, self.CHECK)
            except Exception as e:                              # noqa: BLE001
                log.warning("cuDSS analysis reuse failed (%s: %s): one-shot solves from now on", type(e).__name__, e)
            self.reuse = False
            self.lin.fallbacks += 1
            self.free()
        return self._once(b)

    def _kept(self, b):
        from nvmath.sparse.advanced import DirectSolver
        # The operands live on the GPU, so nvmath works on them in place: new values (self.values, shared
        # by self.A) and a new right-hand side (copied into self._b) are seen without reset_operands, which
        # for a would drop the plan ("Factorization cannot be performed before plan()", server 2026-12-10).
        # Were nvmath to copy them, the factorisation would be stale: the residual check in solve catches it.
        if self._solver is None:
            self._b = b.clone()
            self._solver = DirectSolver(self.A, self._b)
            self._solver.plan()                                  # once: the sparsity is fixed
            self._factored = -1
        else:
            self._b.copy_(b)
        if self._factored != self.version:
            self._solver.factorize()
            self._factored = self.version
        return self._solver.solve()

    def _once(self, b):
        from nvmath.sparse.advanced import DirectSolver
        with DirectSolver(self.A, b) as s:
            s.plan()
            s.factorize()
            x = s.solve()
            return x.cpu().numpy()

    def free(self):
        if self._solver is not None:
            try:
                self._solver.free()
            except Exception:                                   # noqa: BLE001
                pass
        self._solver, self._b, self._factored = None, None, -1

    def __del__(self):
        self.free()


class TorchSolver(NodalSolver):
    name = "torch"
    extra_defaults = {"device": None, "dtype": None, "material": "neo_hookean", "material_params": {},
                      "structure_materials": {}, "structure_fraction": None, "device_tangent": True}

    def __init__(self, problem, options):
        super().__init__(problem, options)
        o = self.options
        dev, o["dtype"], o["newton_tol"] = resolve_torch(o["device"], o["dtype"], o["newton_tol"])   # device.py
        dtype = DTYPES[o["dtype"]]
        groups, extra = None, ""
        if o["structure_materials"]:
            lab = np.asarray(problem.tet_label, np.int64)
            if len(lab) != len(self.tets):
                raise ValueError("torch solver: structure_materials needs problem.npz with tet_label (fem_setup with the "
                                 "structures)")
            mats = {int(k): v for k, v in o["structure_materials"].items()}
            par = ~np.isin(lab, list(mats))
            groups = [(np.flatnonzero(par), o["material"], o["material_params"], 1.0, None)]
            for k, m in sorted(mats.items()):
                idx = np.flatnonzero(lab == k)
                if len(idx):
                    groups.append((idx, m.get("material", "neo_hookean"), m.get("material_params", {}),
                                   float(m["E_ratio"]), float(m["nu"])))
            extra = "; structures: " + ", ".join("label %d %d tets x%.1f nu %.2f" % (k, (lab == k).sum(), m["E_ratio"], m["nu"])
                                            for k, m in sorted(mats.items()))
        scale, self.fraction = None, None
        if o["structure_fraction"]:                              # representation "fraction" (structure_grid.py)
            if o["structure_materials"]:
                raise ValueError("torch solver: structure_materials (conforming) and structure_fraction together")
            from ..structure_grid import describe_fraction, fraction_scale
            scale, self.fraction = fraction_scale(problem, o["structure_fraction"])
            extra = "; structures as volume fraction: " + describe_fraction(self.fraction)
        self.fem = TorchFEM(self.X, self.tets, self.faces, o["material"], o["material_params"], dev, dtype, groups=groups,
                            tet_scale=scale)
        self.lin = LinearSolver(o["linear_solver"], self.fem.device.type == "cuda")
        fe = self.fem
        if self.wall is not None:
            self.tActive = fe.tensor(~self.clamped)
            self.tArea0 = fe.tensor(self.area0)
            self.tQB, self.tQW = fe.tensor(self.qb), fe.tensor(self.qw)
        # tangent, barrier and linear solve on the GPU (cuda, float64, cuDSS); else the host path
        # (blocks copied to the host, scipy CSR, the barrier in numpy: nodal.py)
        self.tangent = None
        if o["device_tangent"] and fe.device.type == "cuda" and dtype == torch.float64 and self.lin.backend == "cudss":
            self.tangent = DeviceTangent(self, fe.device)
            self.core_barrier = self.barrier is not None
            self.tBarrierTets = None if self.barrier_tets is None else \
                torch.as_tensor(self.barrier_tets, dtype=torch.int64, device=fe.device)   # the parenchyma only
        self._log_setup(fe.device, ", %s, material %s %s%s%s" % (o["dtype"], o["material"], o["material_params"] or "", extra,
                                                                ", tangent on the GPU" if self.tangent else ""))

    def _wall(self, U, compute_K):
        """c (pos(g)^2 - pos(g-e)^2) wallN.du on the reference faces (wall_quadrature), wallN / wallG
        held fixed; tangent 2c (pos(g) - pos(g-e)) (wallN x wallN) N_r N_s."""
        fe, faces = self.fem, self.fem.faces
        e = float(self.options["wall_eps"])
        c = self.options["wall_stiffness"] / (2.0 * e)
        b = self.tQB                                                     # (P, 3)
        u = torch.einsum("pr,frk->fpk", b, U[faces])
        n = torch.einsum("pr,frk->fpk", b, fe.tensor(self.wallN)[faces])
        G = torch.einsum("pr,fr->fp", b, fe.tensor(self.wallG)[faces])
        g = (u * n).sum(-1) - G
        pg, pe = g.clamp(min=0.0), (g - e).clamp(min=0.0)
        w = self.tQW[None] * (self.tArea0 * self.tActive)[:, None]       # (F, P)
        f = fe._scatter(faces, torch.einsum("fp,pr,fpk->frk", w * c * (pg ** 2 - pe ** 2), b, n))
        if not compute_K:
            return f, None
        kn = (w * 2.0 * c * (pg - pe))[..., None, None] * n[..., :, None] * n[..., None, :]
        return f, torch.einsum("pr,ps,fpij->frsij", b, b, kn)

    def _assemble(self, U, compute_K, pressure=True, wall=True):
        fe = self.fem
        Ut = fe.tensor(U.reshape(-1, 3))
        F, J = fe.deformation_gradient(Ut)
        if not bool((J > 0).all()):
            return None, None
        f = fe.internal_forces(Ut, self.nu, F)
        Fb = torch.zeros(len(self.faces), 3, 3, 3, 3, dtype=fe.dtype, device=fe.device) if compute_K else None
        if pressure and np.any(self.fq != 0.0):
            f = f + fe.pressure_forces(Ut, self.fq)
            if compute_K:
                Fb = Fb + fe.pressure_blocks(Ut, self.fq)
        if wall and self.wall is not None:
            fw, Fw = self._wall(Ut, compute_K)
            f = f + fw
            if compute_K:
                Fb = Fb + Fw
        act = Kbar = None
        if self.core_barrier:                                    # the barrier on the device (else nodal.py)
            phi, kappa, onset = self.barrier
            bt = self.tBarrierTets
            if not bool(((J if bt is None else J[bt]) > phi).all()):
                return None, None                                # rejected like an inverted tet
            fbar, act, Kbar = fe.barrier(F, J, phi, kappa, onset, compute_K, bt)
            if fbar is not None:
                f = f + fbar
        R = _host(f.reshape(-1))
        if not np.all(np.isfinite(R)):
            return None, None
        if not compute_K:
            return R, None
        Kb = fe.elastic_blocks(F, self.nu)
        if Kbar is not None:
            Kb.index_add_(0, act, Kbar)
        if self.tangent is None:
            return R, self._csr(_host(Kb), _host(Fb))
        self.tangent._sync()                                     # csr_s: the CSR values alone
        t0 = time.time()
        A = self.tangent.assemble(Kb, Fb)
        self.tangent._sync()
        self.times["csr_s"] += time.time() - t0
        return R, A

    def _dfint_dnu(self, U):
        """Derivative of f_int with respect to nu (any material): forward mode in float64 (validated),
        reverse mode per element below it (forward over reverse leaves float32: see TorchFEM._C)."""
        fe = self.fem
        Ut = fe.tensor(U.reshape(-1, 3))
        if fe.dtype != torch.float64:
            return _host(fe.internal_forces_dnu(Ut, self.nu).reshape(-1))
        nu = fe.tensor(self.nu)
        _, d = jvp(lambda n: fe.internal_forces(Ut, n), (nu,), (torch.ones_like(nu),))
        return _host(d.reshape(-1))
