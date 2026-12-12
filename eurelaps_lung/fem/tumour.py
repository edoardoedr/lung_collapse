"""Tumour tracking: a segmented tumour (inputs.tumour, a closed surface inside the lung parenchyma)
carried by the collapse. Passive: the tumour has the lung's stiffness, the mechanics is unchanged.

Each tumour surface point, and the tumour's centroid, is tied once to the tetrahedron of the
inflated lung mesh that contains it (barycentric coordinates); in any deformed state it moves with
the P1 displacement of that tetrahedron's 4 nodes, i.e. exactly the FEM field. A point outside the
mesh (a tumour reaching past the remeshed pleura) is tied to the nearest tetrahedron and moves with
its field extended linearly. The centroid must be inside the lung mesh.

Per state (`TumourTracker.measure`): the deformed tumour surface, its centroid (the material point
of the inflated centroid), the displacement of the centroid, the depth of the centroid below the
lung surface, the closest lung surface point (where to look for it), the distance of the tumour's edge to
the lung surface and the tumour volume (and its change from the inflated one). Over a sequence, the
distance travelled by the centroid (path_mm: the length of its path, frame by frame; displacement_mm is
the straight line from the start). numpy / scipy only.

The same tracker carries the other structures (fem/structures.py): a compact one (config.COMPACT: the
tumour) as above; a tree (airways, arteries, veins: long, branching, its centroid may lie outside the lung)
with compact=False: its surface only, per state the displacement of its points (mean, 95th percentile,
max); no centroid, depth, path or volume. A tree is cut to the lung: its triangles with a point
farther than TREE_CLIP_MM outside the inflated lung are dropped (the model knows only the lung: a branch
in the mediastinum would be carried by the nearest tetrahedron's field, extrapolated far).
"""

import logging

import numpy as np

log = logging.getLogger(__name__)

TREE_CLIP_MM = 5.0                    # a tree's points farther outside the inflated lung are cut away
TREE_KEPT_WARN = 2.0                  # % of a tree's triangles kept below which the side is likely wrong (warning)

TRACK_COLUMNS = ("frame", "load_percent", "volume_percent", "collapse_percent",
                 "centroid_L", "centroid_P", "centroid_S", "disp_L", "disp_P", "disp_S", "disp_mm",
                 "depth_mm", "edge_to_pleura_mm", "pleura_L", "pleura_P", "pleura_S",
                 "path_mm", "volume_mL", "volume_change_percent")


def closed_volume_centroid(P, tris):
    """(volume, centroid) of a closed triangulated surface (divergence theorem; any orientation)."""
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0         # signed volumes of the tets (0, a, b, c)
    V = v.sum()
    if abs(V) < 1e-9:
        return 0.0, P.mean(0)
    return float(abs(V)), (v[:, None] * (a + b + c)).sum(0) / (4.0 * V)


def closest_point_on_triangles(X, P, tris, chunk=256):
    """For each point of X (n, 3): (distance, closest point, triangle) on the surface (P, tris).
    Exact point-triangle distance (Ericson, Real-Time Collision Detection 5.1.5), brute force."""
    A, B, C = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    AB, AC = B - A, C - A
    dist = np.empty(len(X))
    close = np.empty((len(X), 3))
    tri = np.empty(len(X), np.int64)
    for s in range(0, len(X), chunk):
        p = X[s:s + chunk, None, :]                             # (k, 1, 3)
        AP = p - A
        d1, d2 = (AB * AP).sum(-1), (AC * AP).sum(-1)
        BP = p - B
        d3, d4 = (AB * BP).sum(-1), (AC * BP).sum(-1)
        CP = p - C
        d5, d6 = (AB * CP).sum(-1), (AC * CP).sum(-1)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        den = np.where(va + vb + vc == 0, 1.0, va + vb + vc)
        v = vb / den
        w = vc / den
        q = A + v[..., None] * AB + w[..., None] * AC           # inside the face
        # edges and vertices (later assignments take precedence where their region applies)
        e = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)        # edge BC
        t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1.0, (d4 - d3) + (d5 - d6))
        q = np.where(e[..., None], B + t[..., None] * (C - B), q)
        e = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                   # edge AC
        t = d2 / np.where(d2 - d6 == 0, 1.0, d2 - d6)
        q = np.where(e[..., None], A + t[..., None] * AC, q)
        e = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                   # edge AB
        t = d1 / np.where(d1 - d3 == 0, 1.0, d1 - d3)
        q = np.where(e[..., None], A + t[..., None] * AB, q)
        q = np.where(((d6 >= 0) & (d5 <= d6))[..., None], C, q)
        q = np.where(((d3 >= 0) & (d4 <= d3))[..., None], B, q)
        q = np.where(((d1 <= 0) & (d2 <= 0))[..., None], A, q)
        dd = np.linalg.norm(p - q, axis=-1)
        j = dd.argmin(1)
        r = np.arange(len(j))
        dist[s:s + chunk], close[s:s + chunk], tri[s:s + chunk] = dd[r, j], q[r, j], j
    return dist, close, tri


def surface_samples(P, T, n=4):
    """(samples, gap): points of the triangles (P, T) at barycentric steps of 1/n, and gap = the longest edge / n,
    so that every point of the surface lies within gap of a sample (a triangle split in n x n is made of
    triangles with edges <= longest / n, every point of one within that of a corner)."""
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = i + j <= n
    w = np.c_[i[keep], j[keep], n - i[keep] - j[keep]] / float(n)            # (k, 3) barycentric
    V = P[T]                                                               # (m, 3, 3)
    S = np.einsum("kc,mcd->mkd", w, V).reshape(-1, 3)
    L = max(np.linalg.norm(V[:, a] - V[:, b], axis=1).max() for a, b in ((0, 1), (1, 2), (2, 0)))
    return S, L / n


def inside_closed_surface(X, P, tris):
    """Points of X inside the closed surface (P, tris): winding number (solid angles), any orientation."""
    A, B, C = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    out = np.empty(len(X), bool)
    for s in range(0, len(X), 256):
        a, b, c = A - X[s:s + 256, None], B - X[s:s + 256, None], C - X[s:s + 256, None]
        la, lb, lc = (np.linalg.norm(u, axis=-1) for u in (a, b, c))
        num = np.einsum("...i,...i", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("...i,...i", a, b) * lc + np.einsum("...i,...i", b, c) * la \
            + np.einsum("...i,...i", c, a) * lb
        w = 2.0 * np.arctan2(num, den).sum(1) / (4.0 * np.pi)
        out[s:s + 256] = np.abs(w) > 0.5
    return out


def tet_locator(nodes, tets):
    """(T (m, 4, 3), inverse edge matrices, KD-tree of the centroids) of a tet mesh, for locate_in_tets."""
    from scipy.spatial import cKDTree
    T = nodes[tets]
    inv = np.linalg.inv(np.transpose(T[:, 1:] - T[:, :1], (0, 2, 1)))     # x -> (l1, l2, l3)
    return T, inv, cKDTree(T.mean(1))


def locate_in_tets(T, inv, tree, X, k):
    """(tet, barycentric (n, 4), outside flag) of each point X: the containing tetrahedron among the k with
    the nearest centroids, else the candidate whose barycentric coordinates are least negative (the nearest,
    for points outside). In chunks (memory n x k)."""
    k = min(k, len(T))
    if len(X) * k > 4_000_000:
        step = max(1, 4_000_000 // k)
        parts = [locate_in_tets(T, inv, tree, X[i:i + step], k) for i in range(0, len(X), step)]
        return tuple(np.concatenate(z) for z in zip(*parts))
    _, cand = tree.query(X, k=k)
    cand = np.atleast_2d(cand).reshape(len(X), -1)
    rel = X[:, None, :] - T[cand, 0]                            # (n, k, 3)
    l123 = np.einsum("nkij,nkj->nki", inv[cand], rel)
    lam = np.concatenate([1.0 - l123.sum(-1, keepdims=True), l123], -1)    # (n, k, 4)
    score = lam.min(-1)                                         # >= 0 inside
    j = score.argmax(1)
    r = np.arange(len(X))
    return cand[r, j], lam[r, j], score[r, j] < -1e-9


class TumourTracker:
    """The tumour tied to the inflated lung mesh of `problem` (a CollapseProblem)."""

    def __init__(self, problem, points, tris, name="tumour", candidates=24, compact=True):
        self.name = name
        self.compact = compact
        self.problem = problem
        self.X = np.asarray(points, float)
        self.tris = np.asarray(tris, np.int64)
        if len(self.tris) == 0:
            raise ValueError("%s: the surface has no triangles" % name)
        nodes, tets = problem.nodes, problem.tets
        self._T, self._inv, self._tree = tet_locator(nodes, tets)
        self._k = min(candidates, len(tets))
        lung_P, lung_T = problem.reference, problem.tris
        self.cut_triangles = 0
        if not compact:
            self._clip(lung_P, lung_T)
        self.volume_mm3, c = closed_volume_centroid(self.X, self.tris)
        self.c_ref = np.asarray(c, float)
        ins = inside_closed_surface(self.X, lung_P, lung_T) if compact else self._inside
        if not ins.any():
            raise ValueError("%s: no point inside the inflated lung (check the segmentation and the lung side)" % name)
        if compact and not inside_closed_surface(self.c_ref[None], lung_P, lung_T)[0]:
            raise ValueError("%s: its centroid (%s mm, LPS) is outside the inflated lung: the %s must be "
                             "inside the parenchyma (check the segmentation and the lung side)"
                             % (name, np.round(self.c_ref, 1).tolist(), name))
        self.tet, self.bary, self.outside = self._locate(self.X)
        self._relocate()
        if compact:
            (self.c_tet,), (self.c_bary,), _ = self._locate(self.c_ref[None])
        n_out = int((~ins).sum())
        self.points_outside_lung = n_out
        self.max_outside_mm = 0.0
        if n_out:
            d, _, _ = closest_point_on_triangles(self.X[~ins], lung_P, lung_T)
            self.max_outside_mm = float(d.max())
            if compact:                     # a tumour partly outside the lung: worth a look
                log.warning("%s: %d of %d surface points are outside the inflated lung (up to %.1f mm): they move "
                            "with the nearest tetrahedron", name, n_out, len(self.X), self.max_outside_mm)
        if not compact:                     # a tree: expected (the cut, the hilum), one line of log
            n_in = self.cut_triangles + len(self.tris)
            kept = 100.0 * len(self.tris) / n_in
            msg = ("%s: kept the part inside the lung, %d points (%.0f %% of the triangles cut away: mediastinum, "
                   "other lung)%s" % (name, len(self.X), 100.0 - kept,
                                      "; %d points up to %.1f mm outside move with the nearest tetrahedron"
                                      % (n_out, self.max_outside_mm) if n_out else ""))
            if kept < TREE_KEPT_WARN:
                log.warning("%s: only %.1f %% of %s is inside this lung: is it the lung's side?", name, kept, name)
            log.info(msg)
            return
        d_c, _, _ = closest_point_on_triangles(self.c_ref[None], lung_P, lung_T)
        log.info("%s: %d points, %.1f mL, centroid %s mm (LPS), %.1f mm below the pleura, in tetrahedron %d",
                 name, len(self.X), self.volume_mm3 / 1000, np.round(self.c_ref, 1).tolist(), d_c[0], self.c_tet)

    def _clip(self, lung_P, lung_T):
        """A tree cut to the lung: the triangles with a point farther than TREE_CLIP_MM outside are dropped,
        the unused points too. Inside = in a tetrahedron (the winding number only for the others: fast)."""
        from scipy.spatial import cKDTree
        _, _, out = self._locate(self.X)
        ins = ~out
        far = np.zeros(len(self.X), bool)
        o = np.flatnonzero(out)
        if len(o):
            # points far from the surface (the mediastinum, the other lung) need no exact test: the distance to
            # samples of the surface minus their spacing is a lower bound of the distance to it (a point that far
            # and in no tetrahedron is outside: a point deep inside lies in one of its candidate tetrahedra)
            S, gap = surface_samples(lung_P, lung_T)
            d_s, _ = cKDTree(S).query(self.X[o])
            sure = d_s - gap > TREE_CLIP_MM
            # ... unless it lies in a tetrahedron the first search missed (deep inside, past its candidates):
            # only a point within a tetrahedron's circumscribing radius of its centroid can be in it; those
            # are searched again with more candidates
            r_tet = np.linalg.norm(self._T - self._T.mean(1, keepdims=True), axis=2).max()
            s_idx = o[sure]
            d_c, _ = self._tree.query(self.X[s_idx])
            near = s_idx[d_c <= r_tet]
            if len(near):
                _, _, still = self._locate(self.X[near], k=min(8 * self._k, len(self._T)))
                ins[near[~still]] = True
                sure[np.isin(o, near[~still])] = False
            far[o[sure]] = True
            o = o[~sure]                                        # near the surface: exact tests
            if len(o):
                ins[o] = inside_closed_surface(self.X[o], lung_P, lung_T)
                o = o[~ins[o]]
                if len(o):
                    d, _, _ = closest_point_on_triangles(self.X[o], lung_P, lung_T)
                    far[o] = d > TREE_CLIP_MM
        keep = ~far[self.tris].any(1)
        self.cut_triangles = int((~keep).sum())
        if self.cut_triangles:
            used = np.unique(self.tris[keep])
            new = np.full(len(self.X), -1, np.int64)
            new[used] = np.arange(len(used))
            self.X, self.tris, ins = self.X[used], new[self.tris[keep]], ins[used]
            if not len(self.tris):
                raise ValueError("%s: nothing inside the inflated lung (check the segmentation and the lung side)"
                                 % self.name)
        self._inside = ins

    def _relocate(self):
        """The points the first search left outside but within a tetrahedron's circumscribing radius of a
        centroid (deep in the mesh, past their candidates): searched again with 8x the candidates."""
        o = np.flatnonzero(self.outside)
        if not len(o):
            return
        r_tet = np.linalg.norm(self._T - self._T.mean(1, keepdims=True), axis=2).max()
        d_c, _ = self._tree.query(self.X[o])
        o = o[d_c <= r_tet]
        if len(o):
            tet, bary, out = self._locate(self.X[o], k=min(8 * self._k, len(self._T)))
            f = o[~out]
            self.tet[f], self.bary[f], self.outside[f] = tet[~out], bary[~out], False

    def _locate(self, X, k=None):
        """(tet, barycentric (n, 4), outside flag) of each point: the containing tetrahedron among the k
        (default self._k) with the nearest centroids, else the candidate whose barycentric coordinates are
        least negative (the nearest, for points outside). In chunks (memory n x k)."""
        return locate_in_tets(self._T, self._inv, self._tree, X, k or self._k)

    def displaced(self, U, tet, bary):
        """Positions of points tied to (tet, bary) under the nodal displacement U (n_nodes, 3)."""
        T = self._T[tet]
        u = U[self.problem.tets[tet]]                           # (n, 4, 3)
        return np.einsum("na,nai->ni", bary, T + u)

    def measure(self, U, Us=None):
        """The tumour in the state with nodal displacement U (n_nodes, 3) and surface displacement Us
        (the lung surface; default U at the surface nodes): (points, dict of numbers)."""
        U = np.asarray(U, float).reshape(-1, 3)
        if Us is None:
            Us = U[self.problem.surface_nodes]
        pts = self.displaced(U, self.tet, self.bary)
        if not self.compact:                    # a tree: its points' displacement (cut to the lung: no volume)
            d = np.linalg.norm(pts - self.X, axis=1)
            return pts, dict(displacement_mean_mm=float(d.mean()), displacement_p95_mm=float(np.percentile(d, 95)),
                             displacement_max_mm=float(d.max()))
        c = self.displaced(U, np.array([self.c_tet]), self.c_bary[None])[0]
        lung = self.problem.reference + Us
        d_c, q_c, _ = closest_point_on_triangles(c[None], lung, self.problem.tris)
        d_e, _, _ = closest_point_on_triangles(pts, lung, self.problem.tris)
        V, c_shape = closed_volume_centroid(pts, self.tris)
        disp = c - self.c_ref
        return pts, dict(centroid_mm=c.tolist(), displacement_mm=disp.tolist(), displacement_norm_mm=float(
            np.linalg.norm(disp)), depth_mm=float(d_c[0]), closest_pleura_mm=q_c[0].tolist(),
            edge_to_pleura_mm=float(d_e.min()), volume_mL=V / 1000,
            volume_change_percent=100.0 * (V / self.volume_mm3 - 1.0), shape_centroid_mm=np.asarray(c_shape).tolist())

    def reference_info(self):
        out = dict(points=int(len(self.X)), points_outside_lung=self.points_outside_lung,
                   max_outside_mm=self.max_outside_mm, space="LPS")
        if self.compact:
            out.update(volume_mL=self.volume_mm3 / 1000, centroid_mm=self.c_ref.tolist(), centroid_tet=int(self.c_tet))
        else:
            out.update(cut_triangles=self.cut_triangles, cut_beyond_mm=TREE_CLIP_MM)
        return out


def nodal_displacement(problem, solver_state):
    """The nodal displacement (n_nodes, 3) of a core's state, or None if the core keeps another kind."""
    if solver_state is None:
        return None
    U = np.asarray(solver_state, float)
    return U.reshape(-1, 3) if U.size == 3 * len(problem.nodes) else None


def load(path, problem, name="tumour", compact=True):
    """The tracker of the surface file `path` (read in LPS like the lung) on the mesh of `problem`."""
    from ..data_io import read_surface
    s = read_surface(path, "LPS")
    return TumourTracker(problem, s.points, s.tris, name, compact=compact)


def surface(tracker, pts, data=None):
    """The tumour surface at `pts` as a vtk_mesh Surface, with the displacement of its points."""
    from .geometry import polydata
    s = polydata(pts, tracker.tris)
    s.point_data["Displacement_mm"] = pts - tracker.X
    s.point_data["Disp_mag_mm"] = np.linalg.norm(pts - tracker.X, axis=1)
    for k, v in (data or {}).items():
        s.field_data[k] = np.atleast_1d(np.asarray(v, float))
    return s


def polyline(P):
    """A polyline through the points P (n, 3)."""
    from .. import vtk_mesh as vm
    return vm.Surface(np.asarray(P, float), lines=np.c_[np.arange(len(P) - 1), np.arange(1, len(P))])


def write_state(trk, problem, state, out, core=""):
    """<name>_reference.vtp and <name>.vtp in `out`, and the summary entry (None when the core keeps no
    nodal displacement): reference centroid / volume, the inflated and the collapsed measures."""
    from ..data_io import write_surface
    U = nodal_displacement(problem, state.get("solver_state"))
    if U is None:
        log.warning("%s: the %s core keeps no nodal displacement: not tracked", trk.name, core)
        return None
    pts, info = trk.measure(U, state["Us"])
    write_surface(surface(trk, trk.X), out / ("%s_reference.vtp" % trk.name), "LPS")
    if not trk.compact:
        write_surface(surface(trk, pts), out / ("%s.vtp" % trk.name), "LPS")
        log.info("%s: points moved %.1f mm on average (95 %% within %.1f, max %.1f)", trk.name,
                 info["displacement_mean_mm"], info["displacement_p95_mm"], info["displacement_max_mm"])
        return dict(trk.reference_info(), collapsed=info)
    _, ref = trk.measure(np.zeros_like(problem.nodes), np.zeros_like(state["Us"]))
    write_surface(surface(trk, pts, dict(Centroid_LPS=info["centroid_mm"])), out / ("%s.vtp" % trk.name), "LPS")
    log.info("%s: centroid moved %.1f mm %s (LPS), %.1f mm below the pleura (inflated %.1f), edge %.1f mm from it, "
             "volume %+.1f %%; closest pleura point %s", trk.name, info["displacement_norm_mm"],
             np.round(info["displacement_mm"], 1).tolist(), info["depth_mm"], ref["depth_mm"],
             info["edge_to_pleura_mm"], info["volume_change_percent"], np.round(info["closest_pleura_mm"], 1).tolist())
    return dict(trk.reference_info(), collapsed=info, inflated=dict(
        depth_mm=ref["depth_mm"], edge_to_pleura_mm=ref["edge_to_pleura_mm"],
        closest_pleura_mm=ref["closest_pleura_mm"], volume_mL=ref["volume_mL"]))


def write_frames(trk, problem, out, lams, seq, U_final):
    """<name>_###.vtp, <name>_path.vtp and <name>_track.csv in `out`: the structure in each frame of a
    sequence (seq: (surface displacement, solver state) per frame). A frame without its own solver state
    (linear morph, or the run's solution put back as the last frame) uses the run's nodal displacement
    scaled by the load fraction (the exact one for the last frame). Returns what only the frames give,
    for the run's summary: {path_length_mm, frames} (None if not tracked)."""
    from ..data_io import write_surface
    from .geometry import signed_volume
    U_final = nodal_displacement(problem, U_final)
    X_ref, tris = problem.reference, problem.tris
    V0 = signed_volume(X_ref, tris)
    rows, path, travelled = [], [], 0.0
    for i, (lam, (Us, state)) in enumerate(zip(lams, seq)):
        U = nodal_displacement(problem, state)
        if U is None:
            if U_final is None:
                log.warning("%s: no nodal displacement for frame %d (core without it): not tracked", trk.name, i)
                return None
            U = U_final * lam
        pts, m = trk.measure(U, Us)
        if not trk.compact:                                     # a tree: its surface per frame only
            write_surface(surface(trk, pts, dict(LoadFraction=lam)), out / ("%s_%03d.vtp" % (trk.name, i)), "LPS")
            rows.append(i)
            continue
        vol = 100.0 * signed_volume(X_ref + Us, tris) / V0
        write_surface(surface(trk, pts, dict(LoadFraction=lam, Centroid_LPS=m["centroid_mm"])),
                      out / ("%s_%03d.vtp" % (trk.name, i)), "LPS")
        if path:
            travelled += float(np.linalg.norm(np.subtract(m["centroid_mm"], path[-1])))
        path.append(m["centroid_mm"])
        rows.append([i, 100.0 * lam, vol, 100.0 - vol, *m["centroid_mm"], *m["displacement_mm"],
                     m["displacement_norm_mm"], m["depth_mm"], m["edge_to_pleura_mm"], *m["closest_pleura_mm"],
                     travelled, m["volume_mL"], m["volume_change_percent"]])
    if not trk.compact:
        log.info("%s: %d frames", trk.name, len(rows))
        return dict(frames=len(rows))
    write_surface(polyline(np.asarray(path)), out / ("%s_path.vtp" % trk.name), "LPS")
    with open(out / ("%s_track.csv" % trk.name), "w") as f:
        f.write(",".join(TRACK_COLUMNS) + "\n")
        for r in rows:
            f.write("%d," % r[0] + ",".join("%.3f" % v for v in r[1:]) + "\n")
    log.info("%s: centroid travelled %.1f mm (%.1f mm from start to end), depth below the pleura %.1f -> %.1f mm, "
             "volume %+.1f %%; %s_track.csv written", trk.name, travelled, rows[-1][10], rows[0][11], rows[-1][11],
             rows[-1][18], trk.name)
    return dict(path_length_mm=travelled, frames=len(rows))
