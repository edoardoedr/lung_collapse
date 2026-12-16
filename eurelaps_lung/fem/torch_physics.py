"""The equilibrium residual of the collapse model in torch, differentiable with respect to the
displacement: the physics loss of a surrogate (the GNN of GNN_PLAN.md), on any device and dtype.

It is the residual the FEM cores drive to zero (solvers/nodal.py, NodalSolver._assemble_at), all
terms included, with E = 1 (stresses relative to E, lengths in mm):

    R(U) = f_int(U; nu)                       hyperelastic material (TorchFEM, materials.py)
         + sign * q_t * (current area vector / 3) on the nodes of each free surface triangle t
         + f_barrier(U)                       compression limit (nodal.barrier_terms, TorchFEM.barrier)
         - body * body_vec                    body force, direction d: d V_e / 4 on each tet's nodes
         + a_i w(g_i) grad phi(x_i)           wall as a smooth field on the surface nodes
                                              (g_i = phi(x_i) - allow_i, w = wall_field.penalty)

R is (n, 3) over all nodes; at an equilibrium it is zero on the free nodes (`free`): the nodes of
the clamped triangles carry the reactions. A FEM solution of the same problem and load gives
|R_free| at the Newton tolerance (tests/test_torch_physics.py).

The mesh is prepared exactly as the cores do (nodal.mesh_arrays: positive tets, outward faces,
face t = surface triangle t), so U is the cores' nodal displacement (`solver.get_state()`,
`state.npz` "solver_state", reshaped to (n, 3)).

Where the FEM rejects a state (an element inverted, J <= phi in a tet, a surface point out of the
wall grid) the residual is not finite or not defined. For a loss, `barrier_floor` keeps the barrier
finite (J - phi clamped from below) and points out of the grid take the field at the grid border;
`diagnostics(U)` reports how many tets / points are concerned. Only the wall as a smooth field
(solver.wall_update "potential", the cohort's and the prediction's) is supported: the "outer" wall
is a linearisation held by the solver, not a function of U.
"""

import numpy as np
import torch
from scipy import ndimage

from .solvers.nodal import mesh_arrays
from .solvers.torch_solver import DTYPES, TorchFEM


def _basis(f):
    """Cubic B-spline weights of the 4 coefficients around fraction f of a cell, and their derivative
    with respect to f: two tensors (..., 4) (wall_field._basis)."""
    g = 1.0 - f
    w = torch.stack([g ** 3 / 6.0, (3.0 * f ** 3 - 6.0 * f ** 2 + 4.0) / 6.0,
                     (-3.0 * f ** 3 + 3.0 * f ** 2 + 3.0 * f + 1.0) / 6.0, f ** 3 / 6.0], dim=-1)
    d = torch.stack([-0.5 * g ** 2, 1.5 * f ** 2 - 2.0 * f, -1.5 * f ** 2 + f + 0.5, 0.5 * f ** 2], dim=-1)
    return w, d


class TorchWallField:
    """wall_field.WallField in torch: tricubic B-spline of the smoothed signed distance grid (> 0
    outside the cavity), value and gradient at points x (N, 3), differentiable in x (so the wall
    force has its exact tangent by autograd). Same coefficients (ndimage.spline_filter, mirror)."""

    def __init__(self, grid, origin, spacing, device="cpu", dtype=torch.float64):
        self.device, self.dtype = torch.device(device), dtype
        c = ndimage.spline_filter(np.asarray(grid, float), order=3, mode="mirror")
        self.n = torch.as_tensor(np.array(c.shape), device=self.device)
        if bool((self.n < 4).any()):
            raise ValueError("wall field: the grid needs at least 4 points per axis")
        np_dtype = np.float64 if dtype == torch.float64 else np.float32
        self.c = torch.as_tensor(c.astype(np_dtype).ravel(), device=self.device)
        self.origin = torch.as_tensor(np.asarray(origin, np_dtype).reshape(3), device=self.device)
        self.h = float(spacing)
        self.strides = torch.as_tensor([c.shape[1] * c.shape[2], c.shape[2], 1], device=self.device)

    @classmethod
    def from_problem(cls, problem, device="cpu", dtype=torch.float64):
        if not problem.has_wall_field:
            raise ValueError("the problem has no wall field (fem_setup.wall.grid_mm, or scripts/add_wall_field.py)")
        return cls(problem.wall_grid, problem.wall_origin, float(problem.wall_spacing), device, dtype)

    def _t(self, x):
        return (x - self.origin) / self.h

    def inside(self, x):
        """(N,) True for the points the grid covers (one cell from its border, as WallField.inside)."""
        t = self._t(x)
        return ((t >= 1.0) & (t < self.n - 2.0)).all(dim=1)

    def __call__(self, x, gradient=True):
        """phi (N,) [and its gradient (N, 3), 1/mm]. Points out of the grid are moved to its border
        (the FEM rejects them: see inside())."""
        t = self._t(x)
        t = torch.minimum(torch.clamp(t, min=1.0), (self.n - 2.0) - 1e-9)
        i = torch.minimum(torch.floor(t.detach()).long(), self.n - 3)   # in float32 the clamp above can round to n - 2
        f = t - i
        o = torch.arange(-1, 3, device=self.device)
        ix, iy, iz = (i[:, k, None] + o for k in range(3))                              # (N, 4) each
        flat = (ix[:, :, None, None] * self.strides[0] + iy[:, None, :, None] * self.strides[1]
                + iz[:, None, None, :] * self.strides[2])
        C = self.c[flat]                                                                 # (N, 4, 4, 4)
        (wx, dx), (wy, dy), (wz, dz) = (_basis(f[:, k]) for k in range(3))
        phi = torch.einsum("nijk,ni,nj,nk->n", C, wx, wy, wz)
        if not gradient:
            return phi
        g = torch.stack([torch.einsum("nijk,ni,nj,nk->n", C, dx, wy, wz),
                         torch.einsum("nijk,ni,nj,nk->n", C, wx, dy, wz),
                         torch.einsum("nijk,ni,nj,nk->n", C, wx, wy, dz)], dim=1) / self.h
        return phi, g


def penalty(g, stiffness, eps):
    """Wall force law per unit area (wall_field.penalty): (k / 2e) (pos(g)^2 - pos(g - e)^2)."""
    pg, pe = torch.clamp(g, min=0.0), torch.clamp(g - eps, min=0.0)
    return stiffness / (2.0 * eps) * (pg ** 2 - pe ** 2)


class CollapseResidual:
    """R(U) of the collapse FEM on one problem (see the module docstring).

    problem: fem.problem.CollapseProblem. The physics as the core's options (`from_config` takes
    them from a PipelineConfig like fit.make_solver): material, material_params, wall_stiffness,
    wall_eps, wall_update, barrier {phi, stiffness, onset} or None, pressure_sign, structure_fraction
    (the structures as a volume fraction, torch_solver). sign: the
    sign_check result of the run (+1 for the torch core; state.npz "pressure_sign"). tet_scale: the stiffness
    factor per tet (n_tets,) already computed (structure_grid.fraction_scale), used instead of structure_fraction:
    a caller whose mesh is not where the structures' surfaces are (eurelaps_gnn's left-right mirror) gives the
    original mesh's factors (per tet, unchanged by a reflection)."""

    def __init__(self, problem, options=None, sign=1.0, device="cpu", dtype="float64", barrier_floor=None,
                 tet_scale=None):
        o = dict(material="neo_hookean", material_params={}, wall_stiffness=20.0, wall_eps=0.5,
                 wall_update="potential", barrier=None, pressure_sign=1.0, structure_fraction=None)
        o.update({k: v for k, v in (options or {}).items() if k in o})
        self.options = o
        self.dtype = DTYPES[dtype] if isinstance(dtype, str) else dtype
        X, T, _, faces, area0 = mesh_arrays(problem, "torch_physics")
        scale = None                       # representation "fraction": the structures' stiffness per tet
        if tet_scale is not None:
            scale = np.asarray(tet_scale, float)
            if scale.shape != (len(T),):
                raise ValueError("tet_scale: %s values for %d tets" % (scale.shape, len(T)))
        elif o["structure_fraction"]:
            from .structure_grid import fraction_scale
            scale = fraction_scale(problem, o["structure_fraction"])[0]
        self.fem = fe = TorchFEM(X, T, faces, o["material"], o["material_params"], device, self.dtype,
                                 tet_scale=scale)
        self.device = fe.device
        self.n = len(X)
        self.sign = float(o["pressure_sign"]) * float(sign)
        clamped = np.asarray(problem.clamped_tri, bool)
        self.clamped_tri = torch.as_tensor(clamped, device=self.device)
        fixed = np.zeros(self.n, bool)
        fixed[np.unique(faces[clamped])] = True
        self.free = torch.as_tensor(~fixed, device=self.device)               # (n,) nodes with free dofs
        # body force: unit force per reference volume, V_e / 4 on each tet's nodes (times the direction)
        vn = np.zeros(self.n)
        np.add.at(vn, T.ravel(), np.repeat(np.linalg.det(np.stack(
            [X[T[:, k]] - X[T[:, 0]] for k in (1, 2, 3)], axis=2)) / 24.0, 4))
        self.vol_node = fe.tensor(vn)
        # barrier
        b = o["barrier"]
        self.barrier = None if b is None else (float(b["phi"]), float(b.get("stiffness", 1.0)),
                                               float(b.get("onset", 0.1)))
        self.barrier_floor = barrier_floor
        # wall as a smooth field
        self.wall = None
        if problem.has_wall:
            if o["wall_update"] != "potential":
                raise NotImplementedError("torch_physics: only the wall as a smooth field (wall_update "
                                          "'potential'); 'outer' is a linearisation held by the solver")
            if not problem.has_wall_field:
                raise ValueError("the problem has no wall field (fem_setup.wall.grid_mm, or scripts/add_wall_field.py)")
            # TorchFEM below float64 stores X relative to its centre: the field's origin moves with it
            shift = X.mean(axis=0) if self.dtype != torch.float64 else np.zeros(3)
            self.wall = TorchWallField(problem.wall_grid, np.asarray(problem.wall_origin, float) - shift,
                                       float(problem.wall_spacing), device, self.dtype)
            a = np.zeros(self.n)
            act = ~clamped
            np.add.at(a, faces[act].ravel(), np.repeat(area0[act] / 3.0, 3))
            self.surf_node = torch.as_tensor(np.asarray(problem.surface_nodes, np.int64), device=self.device)
            self.wall_area = fe.tensor(a[np.asarray(problem.surface_nodes, np.int64)])
            self.wall_allow = fe.tensor(np.asarray(problem.wall_field_allow, float))
            self.wall_k, self.wall_e = float(o["wall_stiffness"]), float(o["wall_eps"])

    @classmethod
    def from_config(cls, cfg, problem, sign=1.0, device="cpu", dtype="float64", barrier_floor=None,
                    tet_scale=None):
        """The physics of a PipelineConfig (its solver options: wall, material, barrier, structure_fraction)."""
        return cls(problem, cfg.solver_options(), sign, device, dtype, barrier_floor, tet_scale)

    # ---- inputs ----
    def tensor(self, a):
        return self.fem.tensor(a)

    def face_pressure(self, q_tri):
        """p/E per surface triangle (T,) (load.Level.q_tri: NaN on the clamped ones) -> face pressures
        with the sign, zero on the clamped triangles."""
        q = self.tensor(q_tri)
        return torch.where(self.clamped_tri, torch.zeros_like(q), torch.nan_to_num(q) * self.sign)

    # ---- terms ----
    def barrier_forces(self, U, F=None, J=None):
        """(n, 3) barrier forces (zero without a barrier)."""
        if self.barrier is None:
            return torch.zeros_like(U)
        fe = self.fem
        if F is None:
            F, J = fe.deformation_gradient(U)
        phi, kappa, onset = self.barrier
        s = torch.clamp(phi + onset - J, min=0.0)
        act = torch.nonzero(s > 0.0).squeeze(1)
        if act.numel() == 0:
            return torch.zeros_like(U)
        H = torch.linalg.inv(F[act]).transpose(1, 2)
        h = torch.einsum("eij,eaj->eai", H, fe.G[act])
        Ja, sa = J[act], s[act]
        da = Ja - phi
        if self.barrier_floor is not None:
            da = torch.clamp(da, min=float(self.barrier_floor))
        b1 = -3.0 * sa ** 2 / da - sa ** 3 / da ** 2                          # nodal.barrier_terms
        return fe._scatter(fe.T[act], (fe.V[act] * kappa * b1 * Ja)[:, None, None] * h)

    def body_forces(self, direction, body):
        """(n, 3) body force: body * direction * V_e / 4 on each tet's nodes (enters R with a minus)."""
        d = self.tensor(direction).reshape(1, 3)
        return self.vol_node[:, None] * d * self.tensor(body)

    def wall_forces(self, U):
        """(n, 3) wall forces on the surface nodes (zero without a wall)."""
        out = torch.zeros_like(U)
        if self.wall is None:
            return out
        x = self.fem.X[self.surf_node] + U[self.surf_node]
        phi, g = self.wall(x)
        w = penalty(phi - self.wall_allow, self.wall_k, self.wall_e)
        return out.index_add(0, self.surf_node, (self.wall_area * w)[:, None] * g)

    def parts(self, U, q_tri, nu, body=0.0, body_direction=None):
        """The terms of R(U) as a dict of (n, 3) tensors: internal, pressure, barrier, body (with its
        sign in R: minus), wall. U (n, 3) tensor (requires_grad as needed)."""
        fe = self.fem
        F, J = fe.deformation_gradient(U)
        out = dict(internal=fe.internal_forces(U, nu, F), pressure=fe.pressure_forces(U, self.face_pressure(q_tri)),
                   barrier=self.barrier_forces(U, F, J), wall=self.wall_forces(U))
        if body_direction is not None and float(body) != 0.0:
            out["body"] = -self.body_forces(body_direction, body)
        else:
            out["body"] = torch.zeros_like(U)
        return out

    def residual(self, U, q_tri, nu, body=0.0, body_direction=None):
        """R(U) (n, 3): zero on the free nodes at an equilibrium of load (q_tri, nu, body)."""
        return sum(self.parts(U, q_tri, nu, body, body_direction).values())

    def free_residual(self, U, q_tri, nu, body=0.0, body_direction=None):
        """R on the free nodes only (n_free, 3)."""
        return self.residual(U, q_tri, nu, body, body_direction)[self.free]

    # ---- scaling and checks ----
    def jacobi_scale(self, nu):
        """(n, 3) diagonal of the stiffness at rest (elastic only): R / jacobi_scale is a displacement
        in mm, the scale of a physics loss comparable with a displacement loss."""
        fe = self.fem
        F = torch.eye(3, dtype=fe.dtype, device=fe.device).expand(len(fe.T), 3, 3).contiguous()
        Kb = fe.elastic_blocks(F, nu)                                          # (E, 4, 4, 3, 3)
        d = torch.diagonal(torch.diagonal(Kb, dim1=1, dim2=2), dim1=1, dim2=2)  # (E, 3 (i), 4 (a))
        return fe._scatter(fe.T, d.transpose(1, 2))

    def diagnostics(self, U):
        """What the FEM would reject or where the residual is extrapolated: J_min, tets with J <= 0,
        tets with J <= phi, tets in the barrier (J < phi + onset), surface points out of the wall grid."""
        with torch.no_grad():
            _, J = self.fem.deformation_gradient(U)
            out = dict(J_min=float(J.min()), tets_inverted=int((J <= 0).sum()))
            if self.barrier is not None:
                phi, _, onset = self.barrier
                out.update(tets_below_phi=int((J <= phi).sum()), tets_in_barrier=int((J < phi + onset).sum()))
            if self.wall is not None:
                x = self.fem.X[self.surf_node] + U[self.surf_node]
                out["points_out_of_grid"] = int((~self.wall.inside(x)).sum())
                out["wall_max_gap_mm"] = float((self.wall(x, gradient=False) - self.wall_allow).max())
        return out
