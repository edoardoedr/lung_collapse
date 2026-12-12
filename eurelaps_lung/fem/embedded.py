"""Trees embedded in the parenchyma as 1D axial elements on their centrelines (representation "embedded",
fem_setup.structures.representation; NEXT.md, analysis/results.md 7n).

The centreline of a tree (inputs.centrelines.<tree>: polylines with the radius as point data, in the inflated
lung) is resampled into segments of about segment_mm; each end of a segment is tied to the tetrahedron that
contains it by its barycentric coordinates, so the segment's vector is linear in the nodal displacement:

    d = x_b - x_a = sum_k c_k x_k,   c = [-bary_a (4 nodes of tet_a), +bary_b (4 nodes of tet_b)]

and the segment is an axial spring on top of the parenchyma that is still there (the mesh is the fast one,
no refinement, no labels):

    Psi = 1/2 k L0 (lambda - 1)^2,   lambda = |d| / L0,   k = (E_ratio - 1) pi r^2     (E = 1, like the cores)

so that E_ratio has the meaning it has in the conforming model (the tube's E over the parenchyma's: the
parenchyma already gives 1 of it) and E_ratio 1 adds nothing. r = the mean radius of the segment's ends.
Force on node k: c_k s n (s = k (lambda - 1), n = d / |d|); tangent blocks c_k c_l H with

    H = (k / L0) n n^T + (s / |d|) (I - n n^T)                                     (exact; indefinite in compression)

Only the axial stiffness: no bending, no shear (the tube is free to bend with the parenchyma: a first model,
NEXT.md). Nothing depends on nu or on the parenchyma's E (k is relative to it): the fit Jacobian needs no
column of its own.

Points farther than CLIP_MM outside the mesh (the mediastinum, the cut at the hilum) are dropped with their
segments; the others are tied to the nearest tetrahedron (barycentric coordinates extrapolated a little).
numpy + scipy; the centreline files are read with VTK (data_io) only when a tree is given by its file.
"""

import logging

import numpy as np

from .tumour import locate_in_tets, tet_locator

log = logging.getLogger(__name__)

CLIP_MM = 2.0                  # centreline points farther outside the mesh are dropped with their segments
RADIUS_ARRAYS = ("Radius", "MaximumInscribedSphereRadius", "radius", "Radius_mm")
CANDIDATES = 24                # tetrahedra searched per point (8x for the points left outside)


# ------------------------------------------------------------------------------------------------
# centrelines
# ------------------------------------------------------------------------------------------------
def read_centreline(path):
    """(points (n, 3) LPS, 2-point lines (m, 2), radius (n,)) of a centreline file (polylines + radius)."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from .. import vtk_mesh as vm
    from ..data_io import detect_space
    pd = vm.read_polydata(path)
    P = vtk_to_numpy(pd.GetPoints().GetData()).astype(float) if pd.GetPoints() else np.zeros((0, 3))
    if (detect_space(pd, path) or "LPS") == "RAS":
        P[:, :2] *= -1.0
    pdata = pd.GetPointData()
    have = [pdata.GetArrayName(i) for i in range(pdata.GetNumberOfArrays())]
    name = next((a for a in RADIUS_ARRAYS if a in have), None)
    if name is None:
        raise ValueError("%s: no radius array among the point data (%s; looked for %s)"
                         % (path, ", ".join(map(str, have)) or "none", ", ".join(RADIUS_ARRAYS)))
    radius = vtk_to_numpy(pdata.GetArray(name)).astype(float).ravel()
    ca = pd.GetLines()
    if ca is None or ca.GetNumberOfCells() == 0:
        raise ValueError("%s: no lines (a centreline is a polyline)" % path)
    off, conn = vtk_to_numpy(ca.GetOffsetsArray()), vtk_to_numpy(ca.GetConnectivityArray()).astype(np.int64)
    lines = [np.stack([conn[a:b - 1], conn[a + 1:b]], axis=1) for a, b in zip(off[:-1], off[1:]) if b - a >= 2]
    return merge_points(P, np.concatenate(lines) if lines else np.zeros((0, 2), np.int64), radius)


def merge_points(P, lines, radius, tol=1e-3):
    """Points closer than tol (mm) merged and the repeated lines dropped: polylines that share their ends
    (bifurcations) are joined, overlapping copies of a path counted once."""
    key = np.round(np.asarray(P, float) / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    L = np.sort(inv[np.asarray(lines, np.int64)], axis=1)
    L = np.unique(L[L[:, 0] != L[:, 1]], axis=0)
    return np.asarray(P, float)[first], L, np.asarray(radius, float)[first]


def chains(lines, n_points):
    """The polylines of a set of 2-point lines: lists of point indices between the points of degree != 2
    (ends and bifurcations); closed loops are cut at a point."""
    lines = np.asarray(lines, np.int64)
    lines = lines[lines[:, 0] != lines[:, 1]]
    adj = [[] for _ in range(n_points)]
    for e, (a, b) in enumerate(lines):
        adj[a].append((b, e))
        adj[b].append((a, e))
    deg = np.array([len(x) for x in adj])
    used = np.zeros(len(lines), bool)
    out = []
    for start in list(np.flatnonzero((deg > 0) & (deg != 2))) + list(np.flatnonzero(deg == 2)):
        for nxt, e in adj[start]:
            if used[e]:
                continue
            used[e] = True
            path, cur, e_in = [start, nxt], nxt, e
            while deg[cur] == 2 and cur != start:
                (p1, e1), (p2, e2) = adj[cur]
                nxt, e = (p2, e2) if e1 == e_in else (p1, e1)
                if used[e]:
                    break
                used[e] = True
                path.append(nxt)
                cur, e_in = nxt, e
            out.append(path)
    return out


def resample(P, lines, radius, segment_mm):
    """(a, b, r): the segments' end points (m, 3) each and their mean radius (m,), each polyline of the
    centreline resampled into pieces of about segment_mm (at least one per polyline)."""
    A, B, R = [], [], []
    for path in chains(lines, len(P)):
        X, r = P[path], radius[path]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        if s[-1] <= 0:
            continue
        n = max(1, int(round(s[-1] / segment_mm)))
        t = np.linspace(0.0, s[-1], n + 1)
        Y = np.stack([np.interp(t, s, X[:, k]) for k in range(3)], axis=1)
        ry = np.interp(t, s, r)
        A.append(Y[:-1])
        B.append(Y[1:])
        R.append(0.5 * (ry[:-1] + ry[1:]))
    if not A:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(A), np.concatenate(B), np.concatenate(R)


# ------------------------------------------------------------------------------------------------
# the segments on the mesh
# ------------------------------------------------------------------------------------------------
class Segments:
    """The axial elements of all the embedded trees on a tet mesh (nodes, tets):
    nodes (m, 8) mesh nodes, coef (m, 8), L0 (m,), k (m,) relative to the parenchyma's E, tree (m,) index
    into `names`."""

    def __init__(self, nodes, tets, trees, segment_mm):
        """trees: {name: {"E_ratio": r, and "file" or ("points", "lines", "radius")}}."""
        if not segment_mm or segment_mm <= 0:
            raise ValueError("embedded: segment_mm must be > 0")
        T, inv, tree = tet_locator(np.asarray(nodes, float), np.asarray(tets, np.int64))
        r_tet = np.linalg.norm(T - T.mean(1, keepdims=True), axis=2).max()
        tets = np.asarray(tets, np.int64)
        self.names, self.info = [], {}
        parts = []
        for name, t in trees.items():
            ratio = float(t["E_ratio"])
            if ratio < 1.0:
                raise ValueError("embedded %s: E_ratio %g < 1 (an axial element adds stiffness to the parenchyma "
                                 "that is still there: a softer tube needs the conforming representation)" % (name, ratio))
            if "file" in t:
                P, lines, rad = read_centreline(t["file"])
            else:
                P, lines, rad = merge_points(t["points"], t["lines"], t["radius"])
            a, b, r = resample(P, lines, rad, float(segment_mm))
            ends = np.concatenate([a, b])
            tet, bary, out = locate_in_tets(T, inv, tree, ends, CANDIDATES)
            o = np.flatnonzero(out)
            if len(o):                                  # deep points past their candidates: 8x the candidates
                d_c, _ = tree.query(ends[o])
                o = o[d_c <= r_tet]
                if len(o):
                    t2, b2, out2 = locate_in_tets(T, inv, tree, ends[o], 8 * CANDIDATES)
                    f = o[~out2]
                    tet[f], bary[f], out[f] = t2[~out2], b2[~out2], False
            # distance of the points outside to their tetrahedron (its point at the clipped coordinates)
            lc = np.clip(bary, 0.0, None)
            lc /= lc.sum(1, keepdims=True)
            dist = np.where(out, np.linalg.norm(ends - np.einsum("nk,nkj->nj", lc, T[tet]), axis=1), 0.0)
            m = len(a)
            keep = (dist[:m] <= CLIP_MM) & (dist[m:] <= CLIP_MM)
            ta, tb = tet[:m][keep], tet[m:][keep]
            coef = np.concatenate([-bary[:m][keep], bary[m:][keep]], axis=1)
            nd = np.concatenate([tets[ta], tets[tb]], axis=1)
            d0 = np.einsum("mk,mkj->mj", coef, np.asarray(nodes, float)[nd])
            L0 = np.linalg.norm(d0, axis=1)
            ok = L0 > 1e-6
            k = (ratio - 1.0) * np.pi * r[keep] ** 2
            idx = len(self.names)
            self.names.append(name)
            parts.append((nd[ok], coef[ok], L0[ok], k[ok], np.full(int(ok.sum()), idx)))
            length = float(np.linalg.norm(b - a, axis=1).sum())
            kept = float(L0[ok].sum())
            self.info[name] = dict(E_ratio=ratio, segments=int(ok.sum()), length_mm=round(kept, 1),
                                   dropped_mm=round(length - kept, 1), radius_median_mm=round(float(np.median(r[keep]))
                                                                                             if keep.any() else 0.0, 3))
            if not ok.any():
                raise ValueError("embedded %s: no segment inside the lung mesh (check the centreline file and the "
                                 "lung side)" % name)
        self.nodes, self.coef, self.L0, self.k, self.tree = (np.concatenate(z) for z in zip(*parts))
        self.segment_mm = float(segment_mm)

    def __len__(self):
        return len(self.L0)

    def describe(self):
        return ", ".join("%s %d segments %.0f mm (%.0f mm outside dropped), r median %.2f mm, x%g"
                         % (n, v["segments"], v["length_mm"], v["dropped_mm"], v["radius_median_mm"], v["E_ratio"])
                         for n, v in self.info.items())

    def stretch(self, x):
        """lambda of each segment at the node positions x (nn, 3)."""
        d = np.einsum("mk,mkj->mj", self.coef, x[self.nodes])
        return np.linalg.norm(d, axis=1) / self.L0

    def terms(self, x, compute_K):
        """(nodal force (nn, 3), blocks (m, 8, 8, 3, 3) or None, energy) at the node positions x (nn, 3);
        (None, None, None) when a segment has collapsed to a point."""
        d = np.einsum("mk,mkj->mj", self.coef, x[self.nodes])
        l = np.linalg.norm(d, axis=1)
        if np.any(l < 1e-9 * self.L0):
            return None, None, None
        n = d / l[:, None]
        s = self.k * (l / self.L0 - 1.0)                         # axial force
        f = np.zeros_like(x)
        fk = (self.coef * s[:, None])[:, :, None] * n[:, None, :]   # (m, 8, 3)
        for j in range(3):
            f[:, j] = np.bincount(self.nodes.ravel(), weights=fk[..., j].ravel(), minlength=len(x))
        energy = float(0.5 * (self.k * self.L0 * (l / self.L0 - 1.0) ** 2).sum())
        if not compute_K:
            return f, None, energy
        nn = n[:, :, None] * n[:, None, :]
        H = (self.k / self.L0)[:, None, None] * nn + (s / l)[:, None, None] * (np.eye(3) - nn)
        cc = self.coef[:, :, None] * self.coef[:, None, :]       # (m, 8, 8)
        return f, cc[:, :, :, None, None] * H[:, None, None], energy

    def entries(self):
        """(rows, cols) dofs of the tangent entries of terms' blocks, in their order (flattened)."""
        ii, jj = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
        a, b = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        nd = self.nodes
        rows = 3 * nd[:, a][:, :, :, None, None] + ii
        cols = 3 * nd[:, b][:, :, :, None, None] + jj
        return rows.ravel(), cols.ravel()

    def report(self, x):
        """Per tree: the stretch of its segments at x (median, min, max; length-weighted median)."""
        lam = self.stretch(x)
        out = {}
        for i, name in enumerate(self.names):
            m = self.tree == i
            o = np.argsort(lam[m])
            w = np.cumsum(self.L0[m][o])
            out[name] = dict(self.info[name], stretch_min=float(lam[m].min()), stretch_max=float(lam[m].max()),
                             stretch_median=float(lam[m][o][np.searchsorted(w, 0.5 * w[-1])]))
        return out


_cache = {}


def segments(problem, option):
    """Segments of the solver option `embedded` = {"segment_mm": s, "trees": {name: {...}}} on the problem's
    mesh; the files read once per (mesh, files, settings)."""
    import hashlib
    import json
    import os
    h = hashlib.sha1(np.ascontiguousarray(problem.nodes).tobytes() + np.ascontiguousarray(problem.tets).tobytes())
    files = {n: (t["file"], os.path.getmtime(t["file"]) if os.path.exists(t["file"]) else None, t["E_ratio"])
             for n, t in option["trees"].items() if "file" in t}
    key = None
    if len(files) == len(option["trees"]):
        key = (h.hexdigest(), json.dumps(files, sort_keys=True, default=str), option["segment_mm"])
        if key in _cache:
            return _cache[key]
    seg = Segments(problem.nodes, problem.tets, option["trees"], option["segment_mm"])
    if key is not None:
        _cache.clear()
        _cache[key] = seg
    return seg
