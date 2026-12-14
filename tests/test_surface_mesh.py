"""The geometry step's remesh retries (eurelaps_lung/surface_mesh.remesh): which cluster counts are tried,
with ACVD replaced by a stand-in that accepts or rejects a count. The real case behind them (spie_aapm
BE002 left) runs too when its merged surface is given in EURELAPS_BE002_LEFT.

    python tests/test_surface_mesh.py
"""

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

import stubs
from eurelaps_lung import surface_mesh as sm

CFG = SimpleNamespace(target_nodes=480, max_faces=1000, shrink_factor=0.9, max_remesh_attempts=6)


def remesh_with(bad, cap=500):
    """remesh with ACVD replaced: a count in `bad` is rejected; above `cap` the max_faces shrink applies.
    Returns the cluster counts tried (the accepted one last) or the RuntimeError."""
    tried = []

    def attempt(surf, cfg, n, check):
        while n > cap:                                              # remesh_surface's max_faces shrink
            n = int(n * cfg.shrink_factor)
        tried.append(n)
        return SimpleNamespace(n_points=n, n_cells=2 * n, volume=1e6), n, ("bad" if n in bad else None)

    saved = sm._attempt, sm.clean_surface, sm.bad_edge_count, sm.min_angles_deg
    sm._attempt, sm.clean_surface = attempt, lambda s, c: SimpleNamespace(n_points=1, n_cells=1)
    sm.bad_edge_count, sm.min_angles_deg = lambda s: 0, lambda s: np.array([30.0, 50.0])
    logging.getLogger(sm.__name__).setLevel(logging.ERROR)
    try:
        sm.remesh(None, CFG)
        return tried
    except RuntimeError as e:
        return e
    finally:
        sm._attempt, sm.clean_surface, sm.bad_edge_count, sm.min_angles_deg = saved
        logging.getLogger(sm.__name__).setLevel(logging.NOTSET)


def test_first_phase_unchanged():
    # the counts before 0.6.3: 480, then 2 % fewer each time; a surface accepted there gets the same mesh
    assert remesh_with(set()) == [480]
    assert remesh_with({480, 470}) == [480, 470, 461]
    assert remesh_with({480, 470, 461, 452, 443}) == [480, 470, 461, 452, 443, 434]


def test_more_clusters_then_fewer():
    first = [480, 470, 461, 452, 443, 434]
    assert remesh_with(set(first)) == first + [490]
    # BE002 left (2026-12-14): 490 and 499 rejected, 509 over max_faces -> 458 accepted
    assert remesh_with(set(first) | {490, 499}) == first + [490, 499, 458]
    # the upward phase stops at the cap; the downward one goes on from 434
    tried = remesh_with(set(first) | {490, 499, 458})
    assert tried == first + [490, 499, 458, 425], tried
    return "BE002 left's sequence: %s" % (first + [490, 499, 458])


def test_all_rejected():
    e = remesh_with(set(range(1000)))
    assert isinstance(e, RuntimeError), e
    assert "after 15 attempts" in str(e) and "480, 470" in str(e), e


def test_netgen_failure_is_a_problem():
    """A trial Netgen that fails or crashes rejects the surface (it crashes or changes the triangles from one
    run to the next on some surfaces: spie_aapm LUNGx-CT028 left); only a Netgen not installed is not checked."""
    from eurelaps_lung.fem import geometry, volume_mesh
    mesh = SimpleNamespace(points=np.eye(3))
    saved = volume_mesh.tet_mesh, geometry.faces_of, geometry.signed_volume
    geometry.faces_of, geometry.signed_volume = lambda m: np.array([[0, 1, 2]]), lambda P, t: 1.0
    out = {}
    try:
        for name, msg in [("crash", "Netgen failed:\n SYSTEM ERROR: more elements on face\ncheck the surface"),
                          ("other", "Netgen failed:\nsomething else"),
                          ("changed", "Netgen changed the surface triangulation (978 boundary faces, 958 surface triangles)"),
                          ("missing", "Netgen failed:\nModuleNotFoundError: No module named 'netgen'")]:
            def fail(*a, msg=msg, **k):
                raise RuntimeError(msg)
            volume_mesh.tet_mesh = fail
            out[name] = sm.netgen_problem(mesh)
    finally:
        volume_mesh.tet_mesh, geometry.faces_of, geometry.signed_volume = saved
    assert out["crash"] == "Netgen failed (more elements on face)", out
    assert out["other"] == "Netgen failed (Netgen failed)", out
    assert out["changed"].startswith("Netgen changed") and out["missing"] is None, out
    why = "not meshable by Netgen (it %s: a thin fold)" % out["crash"].split(" (")[0].split(" ", 1)[1]
    assert why == "not meshable by Netgen (it failed: a thin fold)", why


def test_be002_left():
    path = os.environ.get("EURELAPS_BE002_LEFT")
    if not path or not Path(path).exists():
        return "skipped: EURELAPS_BE002_LEFT not set (the lobe union of spie_aapm CT-Training-BE002, left)"
    import pyacvd
    import vtk
    if isinstance(pyacvd, MagicMock) or isinstance(vtk, MagicMock):
        return "skipped: needs vtk and pyacvd"
    from eurelaps_lung.config import load_config
    from eurelaps_lung.data_io import read_surface
    cfg = load_config(str(stubs.ROOT / "configs/templates/new_patient.json"), ["physics.emphysema=false"])
    mesh = sm.remesh(read_surface(path, "LPS"), cfg.geometry, check_volume_mesh=True)
    return "%d nodes" % mesh.n_points


if __name__ == "__main__":
    stubs.run_tests(globals())
