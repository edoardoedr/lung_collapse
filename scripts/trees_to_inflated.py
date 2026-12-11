"""Airways and vessels segmented on the pneumothorax CT (collapsed lung) -> the same trees in the inflated lung,
through a patient's collapse fit (Domenico Riggio, 2026-12-10; cross-section kept, deep points, v4: 2026-12-11).

For each patient and tree:
  1. the fit's mesh, deformed by its solution (problem.npz nodes + state.npz solver_state = nodal U, mm, LPS),
     is the collapsed lung as the model sees it;
  2. each point (centreline and surface) is located in a deformed tetrahedron (barycentric coordinates); points
     outside the deformed lung by at most --margin mm take the nearest tetrahedron (extrapolated), farther ones
     are dropped with the cells that use them;
  3. the centreline goes to the same barycentric coordinates in the undeformed (inflated) tetrahedra;
  4. the surface, with --vessels rigid (default): each surface point keeps its offset from the centreline,
     turned by the local rotation of the inverse deformation (polar decomposition of dX/dx, averaged along the
     centreline over --smooth mm; the offsets of the nearby centreline points blended, so that bifurcations do not
     tear): the tree follows the lung (path, length, orientation) but keeps its segmented cross-section. The
     vessels and airways are much stiffer than the parenchyma and are not compressed with it: mapping their
     surface as parenchyma (--vessels follow, the method before) inflates them with the lung (patient_2 v4:
     tree surface x1.8). Without a centreline a tree is mapped as parenchyma (warning).

Inputs (the layout of centerlines_{HD,CZ}_thalweg_wall_haversack_2026-12):
  --fem   DIR  the fits:  DIR/<patient>/fem/setup/problem.npz, DIR/<patient>/runs/<run>/state.npz
  --trees DIR  the trees: DIR/<patient>/final_export_{airways,artery,veins}/clipped_surface.vtk + cut_centerline.vtk
               (or <stem>_clipped_surface.vtk, <stem>_cut_centerline.vtk); SPACE tag, LPS without one
Outputs, --out DIR/<patient>/ (LPS, SPACE tag in the file):
  <tree>_inflated.vtk             the tree in the inflated lung: the input of the model (inputs.<tree>)
  <tree>_centerline_inflated.vtk  its centreline
  <tree>_collapsed_in_lung.vtk    the part of the input kept (in the collapsed lung), for a visual check
  DIR/summary.csv                 per patient and tree: points, % kept, % extrapolated, displacement, inflation
                                  that --vessels follow would give, edge stretch, check in the inflated lung

Server (env lungfem, from the repo):
  python scripts/trees_to_inflated.py --fem /home/jovyan/Dataset_Lungs/HD_dataset/FEM_v4_HD --run fitE_v4 \\
      --trees /home/jovyan/Dataset_Lungs/HD_dataset/centerlines_HD_thalweg_wall_haversack_2026-12 \\
      --out /home/jovyan/Dataset_Lungs/HD_dataset/trees_inflated_fitE_v4
numpy, scipy, VTK (and eurelaps_lung for the space tag and the closest-point test).
"""

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import vtk
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eurelaps_lung.data_io import DEFAULT_SPACE, detect_space        # noqa: E402
from eurelaps_lung.fem.tumour import closest_point_on_triangles      # noqa: E402

log = logging.getLogger("trees_to_inflated")

TREES = {"airways": ("final_export_airways", "airways"),
         "arteries": ("final_export_artery", "artery"),
         "veins": ("final_export_veins", "veins")}
CANDIDATES = 24          # nearest tetrahedron centroids tried; 8x for the points missed deep in the mesh
BLEND_K = 32             # centreline points blended per surface point
BLEND_MM = 0.5           # their weight exp(-(d - d_min) / BLEND_MM)


class Mesh:
    """The fit's mesh: reference (inflated) nodes X, tetrahedra T, nodal displacement U of the fit."""

    def __init__(self, problem, state):
        from eurelaps_lung.fem.problem import CollapseProblem
        p = CollapseProblem.load(problem)
        self.X, self.T = np.asarray(p.nodes, float), np.asarray(p.tets, np.int64)
        self.surf_P, self.surf_T, self.sn = np.asarray(p.reference, float), np.asarray(p.tris, np.int64), p.surface_nodes
        U = np.load(state)["solver_state"].reshape(-1, 3)
        if U.shape != self.X.shape:
            raise ValueError("%s: solver_state is not the nodal displacement of %s (%s vs %s)"
                             % (state, problem, U.shape, self.X.shape))
        self.U, self.x = U, self.X + U
        self.inv = {}
        self._Finv = None

    def _index(self, which):
        if which not in self.inv:
            V = (self.x if which == "deformed" else self.X)[self.T]
            c = V.mean(1)
            self.inv[which] = (V, np.linalg.inv(np.transpose(V[:, 1:] - V[:, :1], (0, 2, 1))), cKDTree(c),
                               float(np.linalg.norm(V - c[:, None], axis=2).max()))
        return self.inv[which]

    def _search(self, which, P, k):
        V, inv, tree, _ = self._index(which)
        if len(P) * k > 4_000_000:                                  # memory n x k
            step = max(1, 4_000_000 // k)
            parts = [self._search(which, P[i:i + step], k) for i in range(0, len(P), step)]
            return tuple(np.concatenate(z) for z in zip(*parts))
        _, cand = tree.query(P, k=k)
        cand = np.asarray(cand).reshape(len(P), -1)
        l123 = np.einsum("nkij,nkj->nki", inv[cand], P[:, None, :] - V[cand, 0])
        lam = np.concatenate([1.0 - l123.sum(-1, keepdims=True), l123], -1)
        j = lam.min(-1).argmax(1)
        r = np.arange(len(P))
        return cand[r, j], lam[r, j], lam[r, j].min(1) >= -1e-9

    def locate(self, which, P):
        """(tet, barycentric (n, 4), inside) of the points P in the "deformed" or "reference" mesh: the containing
        tetrahedron among the nearest centroids, else the candidate with the least negative coordinates. Points
        missed within a tetrahedron's circumscribing radius of a centroid are searched again with 8x the candidates
        (as tumour.TumourTracker._relocate)."""
        k = min(CANDIDATES, len(self.T))
        tet, lam, inside = self._search(which, P, k)
        o = np.flatnonzero(~inside)
        if len(o):
            _, _, tree, r_tet = self._index(which)
            o = o[tree.query(P[o])[0] <= r_tet]
            if len(o):
                t2, l2, i2 = self._search(which, P[o], min(8 * k, len(self.T)))
                f = o[i2]
                tet[f], lam[f], inside[f] = t2[i2], l2[i2], True
                if len(f):
                    log.debug("%d points found deep in the mesh on the second search", len(f))
        return tet, lam, inside

    def Finv(self, tet):
        """dX/dx of the tetrahedra (inverse deformation gradient, collapsed -> inflated), (n, 3, 3)."""
        if self._Finv is None:
            dX = np.transpose(self.X[self.T][:, 1:] - self.X[self.T][:, :1], (0, 2, 1))
            dx = np.transpose(self.x[self.T][:, 1:] - self.x[self.T][:, :1], (0, 2, 1))
            self._Finv = dX @ np.linalg.inv(dx)
        return self._Finv[tet]


def read_poly(path):
    """The file as vtkPolyData in LPS, polygons and lines (centrelines) with their point data. The space from the
    SPACE tag (eurelaps_lung.data_io.detect_space); untagged = LPS, as eurelaps_lung assumes."""
    r = vtk.vtkXMLPolyDataReader() if str(path).endswith(".vtp") else vtk.vtkPolyDataReader()
    r.SetFileName(str(path))
    r.Update()
    pd = r.GetOutput()
    space = detect_space(pd, Path(path)) or DEFAULT_SPACE
    if space != "LPS":
        P = vtk_to_numpy(pd.GetPoints().GetData()).astype(float) * np.array([-1.0, -1.0, 1.0])
        pd.GetPoints().SetData(numpy_to_vtk(np.ascontiguousarray(P), deep=True))
    log.info("read %s/%s: %d points, %d polygons, %d lines, %s", Path(path).parent.name, Path(path).name,
             pd.GetNumberOfPoints(), pd.GetNumberOfPolys(), pd.GetNumberOfLines(), space)
    return pd


def points(pd):
    return vtk_to_numpy(pd.GetPoints().GetData()).astype(float)


def triangles(pd):
    """(m, 3) of the polygons that are triangles (for the edge check)."""
    ca = pd.GetPolys()
    if ca is None or ca.GetNumberOfCells() == 0:
        return np.zeros((0, 3), np.int64)
    off, conn = vtk_to_numpy(ca.GetOffsetsArray()), vtk_to_numpy(ca.GetConnectivityArray())
    tri = np.flatnonzero(np.diff(off) == 3)
    return np.stack([conn[off[tri] + i] for i in range(3)], 1).astype(np.int64)


def subset(pd, keep, P=None):
    """pd with only the points `keep` (bool per point), at positions P[keep] if given, and the polygons / lines all
    of whose points are kept (a line keeps its kept runs)."""
    new = np.full(len(keep), -1, np.int64)
    new[keep] = np.arange(int(keep.sum()))
    out = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray((points(pd) if P is None else P)[keep]), deep=True))
    out.SetPoints(pts)
    for get, put in ((pd.GetPolys, out.SetPolys), (pd.GetLines, out.SetLines)):
        ca = get()
        if ca is None or ca.GetNumberOfCells() == 0:
            continue
        off, conn = vtk_to_numpy(ca.GetOffsetsArray()), vtk_to_numpy(ca.GetConnectivityArray())
        cells = vtk.vtkCellArray()
        for i in range(len(off) - 1):
            ids = conn[off[i]:off[i + 1]]
            if get == pd.GetLines:
                run = []
                for v in list(ids) + [-1]:
                    if v >= 0 and keep[v]:
                        run.append(new[v])
                    else:
                        if len(run) >= 2:
                            cells.InsertNextCell(len(run), run)
                        run = []
            elif keep[ids].all():
                cells.InsertNextCell(len(ids), new[ids])
        put(cells)
    pdata = pd.GetPointData()
    for k in range(pdata.GetNumberOfArrays()):
        a = pdata.GetArray(k)
        if a is None:
            continue
        b = numpy_to_vtk(np.ascontiguousarray(vtk_to_numpy(a)[keep]), deep=True)
        b.SetName(a.GetName())
        out.GetPointData().AddArray(b)
    return out


def write(pd, path):
    w = vtk.vtkPolyDataWriter()
    w.SetFileName(str(path))
    w.SetInputData(pd)
    w.SetHeader("3D Slicer output. SPACE=LPS")
    w.Write()


def map_points(mesh, P, margin):
    """(Q inflated, keep, inside, tet) of the points P of the collapsed CT."""
    tet, lam, inside = mesh.locate("deformed", P)
    d_out = np.zeros(len(P))
    o = np.flatnonzero(~inside)
    if len(o):                                                      # distance to the deformed lung surface
        d_out[o] = closest_point_on_triangles(P[o], mesh.surf_P + mesh.U[mesh.sn], mesh.surf_T)[0]
    Q = np.einsum("nk,nkc->nc", lam, mesh.X[mesh.T[tet]])            # same barycentric coordinates, inflated
    return Q, inside | (d_out <= margin), inside, tet


def rotations(mesh, C, tet, keep, smooth):
    """Local rotation (n, 3, 3) of the inverse deformation at the centreline points: dX/dx of their tetrahedra
    averaged over the kept centreline points within `smooth` mm, then its polar rotation."""
    F = mesh.Finv(tet)
    idx = np.flatnonzero(keep)
    Fs = F.copy()
    if smooth > 0 and len(idx):
        tree = cKDTree(C[idx])
        for i, nb in zip(idx, tree.query_ball_point(C[idx], smooth)):
            Fs[i] = F[idx[nb]].mean(0)
    u, _, vt = np.linalg.svd(Fs)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, :, 2] *= d[:, None]
    return u @ vt


def rigid_surface(P, C, Qc, R, keep_c):
    """Surface points (n, 3) -> inflated, keeping their offset from the centreline turned by the local rotation:
    the blend over the BLEND_K nearest kept centreline points of Qc[a] + R[a] (P - C[a]). Also (anchor distance,
    nearest kept anchor) for the checks."""
    idx = np.flatnonzero(keep_c)
    k = min(BLEND_K, len(idx))
    d, a = cKDTree(C[idx]).query(P, k=k)
    d, a = d.reshape(len(P), k), idx[a.reshape(len(P), k)]
    w = np.exp(-(d - d[:, :1]) / BLEND_MM)
    w /= w.sum(1, keepdims=True)
    off = P[:, None, :] - C[a]                                     # (n, k, 3)
    cand = Qc[a] + np.einsum("nkij,nkj->nki", R[a], off)
    return np.einsum("nk,nki->ni", w, cand), d[:, 0], a[:, 0]


def pull_back(mesh, surf, cl, margin, mode, smooth):
    """(collapsed part kept, inflated surface, inflated centreline or None, record) of one tree."""
    P = points(surf)
    Qf, keep, inside, _ = map_points(mesh, P, margin)               # Qf: the surface mapped as parenchyma
    rec = dict(mode=mode)
    cinfl = None
    Q = Qf
    if cl is not None and cl.GetNumberOfPoints():
        C = points(cl)
        Qc, keep_c, _, tet_c = map_points(mesh, C, margin)
        cinfl = subset(cl, keep_c, Qc)
        rec["centerline_pieces"] = cinfl.GetNumberOfLines()
        if keep_c.any():
            R = rotations(mesh, C, tet_c, keep_c, smooth)
            Qr, d_a, a = rigid_surface(P, C, Qc, R, keep_c)
            # the inflation that "follow" gives: distance surface-centreline after / before
            r0 = np.linalg.norm(P - C[a], axis=1)
            ok = keep & (r0 > 0.5)
            ratio = np.linalg.norm(Qf - Qc[a], axis=1)[ok] / r0[ok]
            gap = np.linalg.norm(Qr - Qf, axis=1)[keep]
            rec.update(follow_radius_ratio_median=float(np.median(ratio)) if len(ratio) else np.nan,
                       follow_radius_ratio_p95=float(np.percentile(ratio, 95)) if len(ratio) else np.nan,
                       rigid_vs_follow_median_mm=float(np.median(gap)) if len(gap) else 0.0,
                       rigid_vs_follow_p95_mm=float(np.percentile(gap, 95)) if len(gap) else 0.0)
            if mode == "rigid":
                Q = Qr
                keep = keep & np.isfinite(d_a)
    elif mode == "rigid":
        log.warning("no centreline: the surface is mapped as parenchyma (inflated with the lung)")
        rec["mode"] = "follow (no centreline)"
    kept = subset(surf, keep)
    infl = subset(surf, keep, Q)
    moved = np.linalg.norm(Q[keep] - P[keep], axis=1)
    # checks: edge stretch of the kept triangles (tears at the bifurcations), inflated points in the inflated lung
    T = triangles(surf)
    T = T[keep[T].all(1)]
    e0 = np.concatenate([np.linalg.norm(P[T[:, i]] - P[T[:, j]], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))])
    e1 = np.concatenate([np.linalg.norm(Q[T[:, i]] - Q[T[:, j]], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))])
    er = e1 / np.maximum(e0, 1e-6)
    _, _, ins_ref = mesh.locate("reference", Q[keep])
    out_ref = np.zeros(int(keep.sum()))
    o = np.flatnonzero(~ins_ref)
    if len(o):
        out_ref[o] = closest_point_on_triangles(Q[keep][o], mesh.surf_P, mesh.surf_T)[0]
    rec.update(points_in=len(P), kept_pct=100.0 * keep.mean(), extrapolated_pct=100.0 * (keep & ~inside).mean(),
               cells=kept.GetNumberOfPolys() + kept.GetNumberOfLines(),
               moved_median_mm=float(np.median(moved)) if len(moved) else 0.0,
               moved_max_mm=float(moved.max()) if len(moved) else 0.0,
               edge_ratio_median=float(np.median(er)) if len(er) else np.nan,
               edge_ratio_p99=float(np.percentile(er, 99)) if len(er) else np.nan,
               edge_ratio_max=float(er.max()) if len(er) else np.nan,
               inside_inflated_pct=100.0 * ins_ref.mean() if len(ins_ref) else 0.0,
               outside_max_mm=float(out_ref.max()) if len(out_ref) else 0.0)
    return kept, infl, cinfl, rec


def find(folder, stem, name):
    for f in (folder / name, folder / ("%s_%s" % (stem, name))):
        if f.is_file():
            return f
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fem", required=True, help="folder with <patient>/fem/setup/problem.npz and <patient>/runs/<run>/")
    ap.add_argument("--run", default="fitE_v4", help="the fit run (default fitE_v4, campaign v4)")
    ap.add_argument("--trees", required=True, help="folder with <patient>/final_export_{airways,artery,veins}/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--patients", nargs="*", help="default: every patient with both a fit and trees")
    ap.add_argument("--margin", type=float, default=6.0, help="points outside the collapsed lung kept up to this, mm")
    ap.add_argument("--vessels", choices=("rigid", "follow"), default="rigid",
                    help="rigid: the cross-section of the segmentation kept; follow: mapped as parenchyma")
    ap.add_argument("--smooth", type=float, default=2.0, help="the local rotation averaged along the centreline, mm")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    fem, trees, out = Path(a.fem), Path(a.trees), Path(a.out)
    patients = a.patients or sorted(p.name for p in fem.iterdir()
                                    if (p / "runs" / a.run / "state.npz").is_file() and (trees / p.name).is_dir())
    log.info("patients: %s", " ".join(patients))
    rows = []
    for pat in patients:
        prob, state = fem / pat / "fem" / "setup" / "problem.npz", fem / pat / "runs" / a.run / "state.npz"
        if not prob.is_file() or not state.is_file():
            log.warning("%s: no %s or %s: skipped", pat, prob, state)
            continue
        mesh = Mesh(prob, state)
        od = out / pat
        od.mkdir(parents=True, exist_ok=True)
        for tree, (folder, stem) in TREES.items():
            surf = find(trees / pat / folder, stem, "clipped_surface.vtk")
            if surf is None:
                log.warning("%s: no clipped_surface.vtk in %s", pat, trees / pat / folder)
                continue
            cl = find(trees / pat / folder, stem, "cut_centerline.vtk")
            kept, infl, cinfl, rec = pull_back(mesh, read_poly(surf), read_poly(cl) if cl else None,
                                               a.margin, a.vessels, a.smooth)
            write(kept, od / ("%s_collapsed_in_lung.vtk" % tree))
            write(infl, od / ("%s_inflated.vtk" % tree))
            if cinfl is not None:
                write(cinfl, od / ("%s_centerline_inflated.vtk" % tree))
            rows.append(dict(patient=pat, tree=tree, **rec))
            log.info("%s %-8s %s: %6d points, %4.1f %% kept (%.1f %% extrapolated), moved median %.1f max %.1f mm, "
                     "follow would inflate x%.2f, edges x%.2f (p99 %.2f), %.1f %% inside the inflated lung",
                     pat, tree, rec["mode"], rec["points_in"], rec["kept_pct"], rec["extrapolated_pct"],
                     rec["moved_median_mm"], rec["moved_max_mm"], rec.get("follow_radius_ratio_median", np.nan),
                     rec["edge_ratio_median"], rec["edge_ratio_p99"], rec["inside_inflated_pct"])
    if rows:
        out.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
        log.info("wrote %s (%d trees)", out / "summary.csv", len(rows))


if __name__ == "__main__":
    main()
