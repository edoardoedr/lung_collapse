"""geometry step - surface meshing.

Slicer segmentation surface (dense, staircase artefacts) -> smooth, watertight,
near-uniform triangle mesh with ~target_nodes nodes, via ACVD clustering (pyacvd).

  1. clean: weld duplicate points, keep the largest component, Taubin smoothing, fill holes
  2. remesh: ACVD with target_nodes clusters, shrunk until faces <= max_faces
  3. relax: light Taubin smoothing, fill holes, watertightness check
  4. the inflated lung: Netgen must fill it keeping its triangles (a trial volume mesh, < 1 s), else
     a thin fold (two faces almost closed on each other, e.g. at the costophrenic sulcus) would stop
     fem_setup; steps 2-4 are retried with other cluster counts until both checks pass (2 % fewer each
     time, then more than target_nodes up to the max_faces cap, then fewer again: see remesh)

All operations are rigid-motion invariant, so the work is done directly in the
output space (LPS <-> RAS is a 180 deg rotation about z).
"""

import logging
import math

import numpy as np

from . import vtk_mesh as vm
from .data_io import as_triangles, read_surface, write_surface

log = logging.getLogger(__name__)


def bad_edge_count(surf):
    """Number of boundary + non-manifold edges (0 = watertight manifold)."""
    return vm.bad_edges(surf)


def close_holes(surf, hole_size):
    if vm.bad_edges(surf) > 0:
        surf = vm.fill_holes(surf, hole_size)
    return surf


def smooth(surf, n_iter, pass_band):
    return vm.smooth_taubin(surf, n_iter=n_iter, pass_band=pass_band) if n_iter > 0 else surf


def clean_surface(surf, cfg):
    surf = vm.clean(surf, tolerance=cfg.merge_tolerance)
    surf = vm.largest_component(surf)              # drop speckle islands
    surf = smooth(surf, cfg.pre_smooth_iters, cfg.smooth_pass_band)
    return close_holes(surf, cfg.hole_size)


def acvd_remesh(surf, n_clusters, min_points_per_cluster, max_subdivisions):
    """ACVD isotropic remesh to ~n_clusters nodes (pyacvd works on pyvista meshes: the only use of
    pyvista in the package)."""
    import pyacvd
    import pyvista as pv
    # each subdivision multiplies the point count by ~4
    ratio = min_points_per_cluster * n_clusters / max(surf.n_points, 1)
    n_sub = 0 if ratio <= 1 else min(max_subdivisions, math.ceil(math.log(ratio, 4)))
    clus = pyacvd.Clustering(pv.wrap(surf.to_vtk()))
    if n_sub > 0:
        clus.subdivide(n_sub)
    clus.cluster(n_clusters)
    return as_triangles(clus.create_mesh())


def remesh_surface(surf, cfg, n_clusters):
    """ACVD remesh, shrinking n_clusters until faces <= max_faces. Returns (mesh, clusters used)."""
    for _ in range(cfg.max_remesh_attempts):
        mesh = acvd_remesh(surf, n_clusters, cfg.min_points_per_cluster, cfg.max_subdivisions)
        log.info("  clusters=%d -> %d pts, %d tris", n_clusters, mesh.n_points, mesh.n_cells)
        if mesh.n_cells <= cfg.max_faces:
            return mesh, n_clusters
        n_clusters = int(n_clusters * cfg.shrink_factor)
    raise RuntimeError("still > %d faces after %d attempts: lower target_nodes"
                       % (cfg.max_faces, cfg.max_remesh_attempts))


def min_angles_deg(surf):
    """Smallest interior angle of every triangle [deg]."""
    tri = np.asarray(surf.points)[surf.tris]
    angles = []
    for i in range(3):
        u = tri[:, (i + 1) % 3] - tri[:, i]
        v = tri[:, (i + 2) % 3] - tri[:, i]
        cos = np.einsum("ij,ij->i", u, v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        angles.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return np.min(angles, axis=0)


NETGEN_CHECK = (10.0, 10)              # maxh [mm], optsteps3d of the trial volume mesh (fem_setup's defaults)


def netgen_problem(mesh):
    """Why Netgen cannot fill the closed surface keeping its triangles (None: it can). Netgen not installed
    here: None, with a warning (fem_setup will tell). A Netgen that fails or crashes is a problem of the
    surface: on some surfaces it crashes or changes the triangles from one run to the next (2026-12-14,
    spie_aapm LUNGx-CT028 left: exit -10 / -11 "more elements on face", or 978 boundary faces for 958
    triangles), so a crash taken as "not checked" let fem_setup fail."""
    import tempfile
    from pathlib import Path
    from .fem.geometry import faces_of, signed_volume
    from .fem.volume_mesh import tet_mesh
    P, tris = np.asarray(mesh.points, float), faces_of(mesh)
    if signed_volume(P, tris) < 0:                      # outward, as fem_setup gives it
        tris = tris[:, ::-1].copy()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            tet_mesh(P, tris, Path(tmp), NETGEN_CHECK[0], 120, NETGEN_CHECK[1])
        except RuntimeError as e:
            msg = str(e)
            if "changed the surface" in msg or "moved the surface" in msg:
                return msg
            if "No module named" in msg:
                log.warning("trial volume mesh not possible here (%s): not checked", msg.splitlines()[0])
                return None
            why = "more elements on face" if "more elements on face" in msg else msg.splitlines()[0].rstrip(":")
            return "Netgen failed (%s)" % why
    return None


def _attempt(surf, cfg, n_clusters, check_volume_mesh):
    """One remesh with n_clusters: (mesh, clusters used, why it is rejected or None)."""
    mesh, n_used = remesh_surface(surf, cfg, n_clusters)
    mesh = smooth(mesh, cfg.post_smooth_iters, cfg.smooth_pass_band)
    mesh = close_holes(mesh, cfg.hole_size)
    n_bad = bad_edge_count(mesh)
    why = ("not watertight (%d bad edges)" % n_bad) if n_bad else None
    if why is None and check_volume_mesh:
        problem = netgen_problem(mesh)
        if problem:
            why = "not meshable by Netgen (it %s: a thin fold)" % problem.split(" (")[0].split(" ", 1)[1]
    return mesh, n_used, why


def remesh(surf, cfg, check_volume_mesh=False):
    """Dense surface -> clean, uniform, watertight mesh (the whole step without the file I/O).
    check_volume_mesh: also retry until Netgen fills it keeping its triangles (the inflated lung).

    ACVD can leave a few non-manifold edges, and whether it does depends on the cluster count nearly at random
    (spie_aapm BE002 left, 2026-12-14: 480, 470, 461, 452, 443, 434 rejected; 450, 460, 500 accepted). The
    retries: (1) 2 % fewer clusters each time, max_remesh_attempts times: the sequence before 0.6.3, so every
    surface it meshed gives the same mesh; then, only if all failed, (2) 2, 4, ... % more clusters than
    target_nodes, up to the max_faces cap, and (3) still fewer, 2 % a time, max_remesh_attempts more."""
    surf = clean_surface(surf, cfg)
    log.info("cleaned: %d pts, %d tris, bad edges %d",
             surf.n_points, surf.n_cells, bad_edge_count(surf))
    attempts = cfg.max_remesh_attempts
    fewer = lambda n: n - max(1, round(0.02 * n))
    tried = []

    def attempt(n):
        mesh, n_used, why = _attempt(surf, cfg, n, check_volume_mesh)
        tried.append(n_used)
        if why is not None:
            log.warning("remeshed surface is %s with %d clusters", why, n_used)
        return mesh, n_used, why

    n = cfg.target_nodes
    for _ in range(attempts):                                       # (1)
        mesh, n_used, why = attempt(n)
        if why is None:
            break
        n = fewer(n_used)
    if why is not None:                                             # (2)
        for k in range(1, attempts + 1):
            want = round(cfg.target_nodes * (1 + 0.02 * k))
            mesh, n_used, why = attempt(want)
            if why is None or n_used < want:                        # accepted, or at the max_faces cap
                break
    if why is not None:                                             # (3)
        for _ in range(attempts):
            mesh, n_used, why = attempt(n)
            if why is None:
                break
            n = fewer(n_used)
    if why is not None:
        raise RuntimeError("remeshed surface is %s after %d attempts (clusters %s): try other surface nodes "
                           "(geometry.target_nodes)" % (why, len(tried), ", ".join(map(str, tried))))
    if len(tried) > 1:
        log.info("accepted with %d clusters (attempt %d)", n_used, len(tried))
    ang = min_angles_deg(mesh)
    log.info("final: %d pts, %d tris, volume %.1f mL, min angle min/mean %.1f/%.1f deg",
             mesh.n_points, mesh.n_cells, mesh.volume / 1000.0, ang.min(), ang.mean())
    return mesh


def run(cfg):
    """geometry step: remesh the inflated lung (the model's surface) and, if there is one, the
    collapsed lung (the target), with the same settings. Returns the output paths."""
    done = []
    for name, src in (("inflated", cfg.inflated), ("collapsed", cfg.collapsed)):
        if src is None:
            continue
        log.info("%s lung: %s", name, src.name)
        mesh = remesh(read_surface(src, space="LPS", input_space=cfg.input_space), cfg,
                      check_volume_mesh=name == "inflated")    # the volume mesh is the inflated lung's
        write_surface(mesh, cfg.outputs[name], "LPS")
        log.info("wrote %s (LPS)", cfg.outputs[name])
        done.append(cfg.outputs[name])
    return done
