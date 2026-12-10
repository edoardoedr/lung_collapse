"""Airways and vessels segmented on the pneumothorax CT (collapsed lung) -> the same trees in the inflated lung,
through a patient's collapse fit (Domenico Riggio, 2026-12-10; the method of the v2 samples of 2026-12-08).

For each patient:
  1. the fit's mesh, deformed by its solution (problem.npz nodes + state.npz solver_state = nodal U, mm, LPS),
     is the collapsed lung as the model sees it;
  2. each point of a tree (pruned surface, and its centreline when there is one) is located in a deformed
     tetrahedron (barycentric coordinates); points outside the deformed lung by at most --margin mm take
     the nearest tetrahedron (extrapolated), farther ones are dropped with the cells that use them;
  3. each kept point is put at the same barycentric coordinates in the undeformed (inflated) tetrahedron.

Inputs (defaults = the HD layout; the CZ one the same with its own folders):
  --fem   DIR  the fits:  DIR/<patient>/fem/setup/problem.npz, DIR/<patient>/runs/<run>/state.npz
  --trees DIR  the trees: DIR/<patient>/final_export_airways/airways_clipped_surface.vtk (+ airways_cut_centerline.vtk),
               final_export_artery/artery_*, final_export_veins/veins_*  (any SPACE tag; RAS without one)
Outputs, --out DIR/<patient>/ (LPS, SPACE tag in the file):
  <tree>_inflated.vtk             the tree in the inflated lung: the input of the model (inputs.<tree>)
  <tree>_centerline_inflated.vtk  its centreline, when there is one
  <tree>_collapsed_in_lung.vtk    the part of the input kept (in the collapsed lung), for a visual check
  DIR/summary.csv                 per patient and tree: points, % kept, % extrapolated, displacement, check

Server (env lungfem, from the repo, so that eurelaps_lung imports):
  python scripts/trees_to_inflated.py --fem /home/jovyan/Dataset_Lungs/HD_dataset/FEM_v3_HD --run fitE_on003 \\
      --trees /home/jovyan/Dataset_Lungs/HD_dataset/centerlines_HD --out /home/jovyan/Dataset_Lungs/HD_dataset/trees_inflated_v3
numpy, scipy, VTK (and eurelaps_lung for the surface I/O and the closest-point test).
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
CANDIDATES = 24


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

    def locate(self, nodes, P):
        """(tet, barycentric (n, 4), inside) of the points P in the mesh with node positions `nodes`."""
        key = id(nodes)
        if key not in self.inv:
            V = nodes[self.T]
            self.inv[key] = (V, np.linalg.inv(np.transpose(V[:, 1:] - V[:, :1], (0, 2, 1))),
                             cKDTree(V.mean(1)))
        V, inv, tree = self.inv[key]
        _, cand = tree.query(P, k=min(CANDIDATES, len(self.T)))
        tet = cand[:, 0].copy()
        lam = np.zeros((len(P), 4))
        found = np.zeros(len(P), bool)
        best = np.full(len(P), -np.inf)
        for j in range(cand.shape[1]):
            c = cand[:, j]
            l = np.einsum("nij,nj->ni", inv[c], P - V[c, 0])
            l = np.c_[1.0 - l.sum(1), l]
            score = l.min(1)
            better = (~found) & (score > best)
            tet[better], lam[better], best[better] = c[better], l[better], score[better]
            found |= score >= -1e-9
        return tet, lam, found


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
    log.info("read %s: %d points, %d polygons, %d lines, %s", Path(path).name, pd.GetNumberOfPoints(),
             pd.GetNumberOfPolys(), pd.GetNumberOfLines(), space)
    return pd


def subset(pd, keep):
    """pd with only the points `keep` (bool per point) and the polygons / lines all of whose points are kept."""
    new = np.full(len(keep), -1, np.int64)
    new[keep] = np.arange(int(keep.sum()))
    out = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(vtk_to_numpy(pd.GetPoints().GetData())[keep]), deep=True))
    out.SetPoints(pts)
    for get, put in ((pd.GetPolys, out.SetPolys), (pd.GetLines, out.SetLines)):
        ca = get()
        if ca is None or ca.GetNumberOfCells() == 0:
            continue
        off, conn = vtk_to_numpy(ca.GetOffsetsArray()), vtk_to_numpy(ca.GetConnectivityArray())
        cells = vtk.vtkCellArray()
        for i in range(len(off) - 1):
            ids = conn[off[i]:off[i + 1]]
            if get == pd.GetLines:                                  # a line: keep its kept runs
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


def pull_back(mesh, pd, margin):
    """(collapsed part kept, inflated tree, record) of one polydata."""
    P = vtk_to_numpy(pd.GetPoints().GetData()).astype(float)
    tet, lam, inside = mesh.locate(mesh.x, P)
    d_out = np.zeros(len(P))
    o = np.flatnonzero(~inside)
    if len(o):                                                      # distance to the deformed lung surface
        d_out[o] = closest_point_on_triangles(P[o], mesh.surf_P + mesh.U[mesh.sn], mesh.surf_T)[0]
    keep = inside | (d_out <= margin)
    Q = np.einsum("nk,nkc->nc", lam, mesh.X[mesh.T[tet]])            # same barycentric coordinates, inflated
    kept = subset(pd, keep)
    infl = subset(pd, keep)
    infl.GetPoints().SetData(numpy_to_vtk(np.ascontiguousarray(Q[keep]), deep=True))
    moved = np.linalg.norm(Q[keep] - P[keep], axis=1)
    # check: the inflated points inside the inflated lung
    _, _, ins_ref = mesh.locate(mesh.X, Q[keep])
    out_ref = np.zeros(int(keep.sum()))
    o = np.flatnonzero(~ins_ref)
    if len(o):
        out_ref[o] = closest_point_on_triangles(Q[keep][o], mesh.surf_P, mesh.surf_T)[0]
    rec = dict(points_in=len(P), kept_pct=100.0 * keep.mean(), extrapolated_pct=100.0 * (keep & ~inside).mean(),
               cells=kept.GetNumberOfPolys() + kept.GetNumberOfLines(),
               moved_median_mm=float(np.median(moved)) if len(moved) else 0.0,
               moved_max_mm=float(moved.max()) if len(moved) else 0.0,
               inside_inflated_pct=100.0 * ins_ref.mean() if len(ins_ref) else 0.0,
               outside_max_mm=float(out_ref.max()) if len(out_ref) else 0.0)
    return kept, infl, rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fem", required=True, help="folder with <patient>/fem/setup/problem.npz and <patient>/runs/<run>/")
    ap.add_argument("--run", default="fitE_on003", help="the fit run (default fitE_on003, campaign v3)")
    ap.add_argument("--trees", required=True, help="folder with <patient>/final_export_{airways,artery,veins}/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--patients", nargs="*", help="default: every patient with both a fit and trees")
    ap.add_argument("--margin", type=float, default=6.0, help="points outside the collapsed lung kept up to this, mm")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    fem, trees, out = Path(a.fem), Path(a.trees), Path(a.out)
    patients = a.patients or sorted(p.name for p in fem.iterdir()
                                    if (p / "runs" / a.run / "state.npz").is_file() and (trees / p.name).is_dir())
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
            surf = trees / pat / folder / ("%s_clipped_surface.vtk" % stem)
            if not surf.is_file():
                log.warning("%s: no %s", pat, surf)
                continue
            kept, infl, rec = pull_back(mesh, read_poly(surf), a.margin)
            write(kept, od / ("%s_collapsed_in_lung.vtk" % tree))
            write(infl, od / ("%s_inflated.vtk" % tree))
            cl = trees / pat / folder / ("%s_cut_centerline.vtk" % stem)
            pieces = 0
            if cl.is_file():
                _, cinfl, _ = pull_back(mesh, read_poly(cl), a.margin)
                write(cinfl, od / ("%s_centerline_inflated.vtk" % tree))
                pieces = cinfl.GetNumberOfLines()
            rows.append(dict(patient=pat, tree=tree, centerline_pieces=pieces, **rec))
            log.info("%s %-8s %6d points, %4.1f %% kept (%.1f %% extrapolated), moved median %.1f max %.1f mm, "
                     "%.1f %% inside the inflated lung", pat, tree, rec["points_in"], rec["kept_pct"],
                     rec["extrapolated_pct"], rec["moved_median_mm"], rec["moved_max_mm"], rec["inside_inflated_pct"])
    if rows:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
        log.info("wrote %s (%d trees)", out / "summary.csv", len(rows))


if __name__ == "__main__":
    main()
