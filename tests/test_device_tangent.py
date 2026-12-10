"""The torch core's GPU path (torch_solver.DeviceTangent, the barrier in the core) against its host
path, on karl04 with the barrier active and the smooth-field wall in contact. Runs on the CPU: the
DeviceTangent is forced on the cpu device and cuDSS is replaced by scipy, so everything but the
nvmath calls is checked (assembly of the CSR values, barrier on the device, wall blocks added in
place, the kept factorisation and its versions, the residual check and the one-shot fallback).
Needs the real torch (Mac: conda env lungfem); skipped with the stubs or without the local setup.

    /opt/miniconda3/envs/lungfem/bin/python tests/test_device_tangent.py
"""

from unittest.mock import MagicMock

import numpy as np

import stubs
import torch
from test_wall_potential import load, problem

BARRIER = dict(phi=0.15, stiffness=1.0, onset=0.1)
OPTS = dict(wall_update="potential", adaptive_steps=True, warm_substeps=True, newton_tol=1e-9, newton_maxit=50,
            max_solve_s=600, barrier=BARRIER, device="cpu", dtype="float64", linear_solver="scipy")
_cache = {}


def _skip():
    return isinstance(torch, MagicMock) or problem() is None


def _solver(device_tangent, scipy_cudss=None, p=None, **opts):
    """A torch solver on karl04; device_tangent: the GPU path forced on the cpu, cuDSS replaced by scipy."""
    from scipy.sparse.linalg import spsolve
    from eurelaps_lung.fem.solvers.torch_solver import DeviceTangent, TorchSolver
    p = p or problem()
    s = TorchSolver(p, {**OPTS, **opts})
    free = ~p.clamped_tri
    labels = -np.ones(len(p.tris), np.int64)
    labels[free] = np.arange(free.sum())
    s.set_regions(labels, int(free.sum()))
    if device_tangent:
        t = DeviceTangent(s, s.fem.device)
        calls = dict(kept=0, factorize=0, once=0)

        def kept(b):
            calls["kept"] += 1
            if t._factored != t.version:
                calls["factorize"] += 1
                t._factored = t.version
                t._lu = t.to_scipy().tocsc()
            x = torch.as_tensor(spsolve(t._lu, b.numpy()))
            return scipy_cudss(x) if scipy_cudss else x

        def once(b):
            calls["once"] += 1
            return np.asarray(spsolve(t.to_scipy().tocsc(), b.numpy()))

        t._kept, t._once, t.calls = kept, once, calls
        s.tangent, s.core_barrier = t, True
        s.tBarrierTets = None if s.barrier_tets is None else torch.as_tensor(s.barrier_tets)
    return s


def _state(s0):
    """A converged state with the barrier active and points in wall contact (cached)."""
    if "U" not in _cache:
        assert s0.solve(load(problem(), 1.2, 1.4e-3), 0.30) is not None, s0.stats()
        _cache["U"] = s0.U.copy()
    return _cache["U"]


def test_same_tangent_and_residual():
    if _skip():
        return "skipped"
    host, dev = _solver(False), _solver(True)
    U = _state(host)
    rep = host.barrier_report(U)
    assert rep["tets_active"] > 0, rep
    for s in (host, dev):
        s.nu, s.fq = 0.30, host.fq
    R0, A0 = host._assemble_at(U, True)
    R1, A1 = dev._assemble_at(U, True)
    dA = abs(A0 - A1.to_scipy()).max() / abs(A0).max()
    dR = np.abs(R0 - R1).max() / np.abs(R0).max()
    assert dA < 1e-12 and dR < 1e-12, (dA, dR)
    n = len(host.field_pos)
    return "%d tets in the barrier, %d wall entries: tangent rel %.1e, residual rel %.1e" % (rep["tets_active"], n, dA, dR)


def test_structures_barrier_on_parenchyma():
    """Model accurate: a structure with a material of its own (x5 stiffer, nu 0.40) on half of the tets in
    the barrier zone; the barrier acts on the parenchyma only, on the device as on the host."""
    if _skip():
        return "skipped"
    import dataclasses
    host0 = _solver(False)
    U = _state(host0)
    F = np.eye(3) + np.einsum("eai,eaj->eij", U.reshape(-1, 3)[host0.tets], host0.Gr)
    zone = np.flatnonzero(np.linalg.det(F) < BARRIER["phi"] + BARRIER["onset"])
    lab = np.zeros(len(host0.tets), np.int8)
    lab[zone[::2]] = 3
    p = dataclasses.replace(problem(), tet_label=lab)
    mats = {"3": {"E_ratio": 5.0, "nu": 0.40}}
    host, dev = _solver(False, p=p, structure_materials=mats), _solver(True, p=p, structure_materials=mats)
    assert len(host.barrier_tets) == len(lab) - (lab == 3).sum()
    for s in (host, dev):
        s.nu, s.fq = 0.30, host0.fq
    R0, A0 = host._assemble_at(U, True)
    R1, A1 = dev._assemble_at(U, True)
    dA = abs(A0 - A1.to_scipy()).max() / abs(A0).max()
    dR = np.abs(R0 - R1).max() / np.abs(R0).max()
    assert dA < 1e-12 and dR < 1e-12, (dA, dR)
    _, e, act, _, _ = host._barrier(U, False)
    assert not np.isin(act, np.flatnonzero(lab == 3)).any()
    return "%d structure tets out of %d in the barrier zone: tangent rel %.1e, residual rel %.1e" % (
        (lab == 3).sum(), len(zone), dA, dR)


def test_same_solution():
    if _skip():
        return "skipped"
    host, dev = _solver(False), _solver(True)
    assert host.solve(load(problem(), 1.2, 1.4e-3), 0.30) is not None, host.stats()
    U0 = host.U
    Us = dev.solve(load(problem(), 1.2, 1.4e-3), 0.30)
    assert Us is not None, dev.stats()
    d = np.abs(dev.U - U0).max()
    c = dev.tangent.calls
    assert d < 1e-8, d
    assert c["once"] == 0 and dev.stats()["linear_fallbacks"] == 0, c
    assert c["factorize"] <= c["kept"], c
    J = dev.jacobian(load(problem(), 1.2, 1.4e-3), 0.30, with_nu=True)
    J0 = host.jacobian(load(problem(), 1.2, 1.4e-3), 0.30, with_nu=True)
    dj = np.abs(J - J0).max() / np.abs(J0).max()
    assert dj < 1e-8, dj
    return ("max diff %.1e mm, %d Newton iterations, %d solves on %d factorisations, Jacobian (one-shot) rel %.1e"
            % (d, dev.stats()["newton_iters"], c["kept"], c["factorize"], dj))


def test_reuse_keeps_factorisation():
    """newton_reuse: the Newton reuses the device factorisation (no new one while the values do not change)."""
    if _skip():
        return "skipped"
    OPTS.update(newton_reuse=0.8, newton_reuse_max=4)
    try:
        dev = _solver(True)
    finally:
        OPTS.pop("newton_reuse"), OPTS.pop("newton_reuse_max")
    assert dev.solve(load(problem(), 1.2, 1.4e-3), 0.30) is not None, dev.stats()
    c, st = dev.tangent.calls, dev.stats()
    assert st["newton_reused"] > 0 and c["factorize"] < c["kept"], (c, st["newton_reused"])
    d = np.abs(dev.U - _state(_solver(False))).max()
    assert d < 1e-6, d
    return "%d reused iterations: %d solves on %d factorisations; %.1e mm from full Newton" % (
        st["newton_reused"], c["kept"], c["factorize"], d)


def test_bad_kept_solve_falls_back():
    """A wrong solve on the kept analysis is caught by the residual check and redone one-shot."""
    if _skip():
        return "skipped"
    dev = _solver(True, scipy_cudss=lambda x: x * (1 + 1e-4))
    assert dev.solve(load(problem(), 1.2, 1.4e-3), 0.30) is not None, dev.stats()
    c = dev.tangent.calls
    assert dev.stats()["linear_fallbacks"] == 1 and c["kept"] == 1 and c["once"] > 0 and not dev.tangent.reuse, c
    d = np.abs(dev.U - _state(_solver(False))).max()
    assert d < 1e-8, d
    return "1 fallback, then %d one-shot solves; %.1e mm from the host path" % (c["once"], d)


if __name__ == "__main__":
    stubs.run_tests(globals())
