"""Calibre of the trees in the collapsed lung against the contralateral (inflated) lung of the same CT.

The thalweg centrelines (05_branch_tree.vtk: lines with cell data Generation, Blanking and point data Radius)
cover both lungs. Each line segment is assigned to the collapsed lung (inputs.collapsed), to the contralateral
lung (inputs.contralateral) or to neither (mediastinum); per tree and generation band, the length-weighted
median radius on each side and their ratio. The ratio squared is the lumen area ratio, to compare with the
volume ratio J of the trees' tetrahedra in the model (scripts/tree_compression.py).

Caveats: left and right trees differ (fewer lobes on the left), so the ratio is read on the cohort; the vessels
of the collapsed lung lie in dense tissue (blood and atelectatic tissue are close in HU) and the perfusion of a
collapsed lung drops (hypoxic vasoconstriction), so their radius is less reliable than that of the airways
(air lumen); radii near the voxel size are biased.

Mac, env lungct, NAS mounted:
  python scripts/tree_radius_ratio.py [patient ...] [--nas /Volumes/bims-data/LungCollapseProject/Datasets]
      [--out analysis/tree_radius_ratio.csv]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TREES = {"airways": "final_export_airways", "arteries": "final_export_artery", "veins": "final_export_veins"}
BANDS = [(0, 3), (4, 6), (7, 9), (10, 99)]


def segments(path):
    """(midpoints, lengths, generations, radii) of the unblanked line segments of a centreline file."""
    import pyvista as pv
    tr = pv.read(path)
    G = np.asarray(tr.cell_data["Generation"])
    B = np.asarray(tr.cell_data["Blanking"]) if "Blanking" in tr.cell_data else np.zeros(len(G))
    R = np.asarray(tr.point_data["Radius"])
    lines, i, c = tr.lines, 0, 0
    mids, lens, gens, rads = [], [], [], []
    while i < len(lines):
        n = lines[i]
        ids = lines[i + 1:i + 1 + n]
        i += n + 1
        if B[c] == 0 and n > 1:
            P = tr.points[ids]
            mids.append(0.5 * (P[1:] + P[:-1]))
            lens.append(np.linalg.norm(P[1:] - P[:-1], axis=1))
            gens.append(np.full(n - 1, G[c]))
            rads.append(0.5 * (R[ids][1:] + R[ids][:-1]))
        c += 1
    return np.vstack(mids), np.concatenate(lens), np.concatenate(gens), np.concatenate(rads)


def inside(points, surface_files):
    import pyvista as pv
    out = np.zeros(len(points), bool)
    cloud = pv.PolyData(points)
    for f in surface_files:
        s = pv.read(f).extract_surface().triangulate()
        out |= np.asarray(cloud.select_enclosed_points(s, check_surface=False)["SelectedPoints"]).astype(bool)
    return out


def wmedian(x, w):
    if len(x) == 0:
        return float("nan")
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patients", nargs="*")
    ap.add_argument("--nas", default="/Volumes/bims-data/LungCollapseProject/Datasets")
    ap.add_argument("--out", default=os.path.join(REPO, "analysis", "tree_radius_ratio.csv"))
    a = ap.parse_args()
    pats = a.patients or [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(REPO, "configs", "*.json")))]
    rows = []
    for p in pats:
        cfg = json.load(open(os.path.join(REPO, "configs", p + ".json")))
        data = os.path.join(REPO, "Input_Data", p)
        inp = cfg["inputs"]
        contra = inp.get("contralateral") or []
        contra = [contra] if isinstance(contra, str) else contra
        if not contra:
            print("%s: no contralateral lung in the config, skipped" % p)
            continue
        ds = "HD" if p.startswith("karl") else "CZ"
        base = os.path.join(a.nas, "%s_dataset" % ds, "centerlines_%s_thalweg_wall_haversack_2026-12" % ds, p)
        for t, d in TREES.items():
            f = os.path.join(base, d, "supporting_files", "05_branch_tree.vtk")
            if not os.path.isfile(f):
                print("%s %s: %s missing" % (p, t, f))
                continue
            M, L, g, r = segments(f)
            col = inside(M, [os.path.join(data, inp["collapsed"])])
            con = inside(M, [os.path.join(data, c) for c in contra])
            for lo, hi in BANDS:
                band = (g >= lo) & (g <= hi)
                rc, ri = wmedian(r[band & col], L[band & col]), wmedian(r[band & con], L[band & con])
                rows.append(dict(patient=p, tree=t, generations="%d-%d" % (lo, hi),
                                 length_collapsed_mm=round(float(L[band & col].sum()), 1),
                                 length_contralateral_mm=round(float(L[band & con].sum()), 1),
                                 radius_collapsed_mm=round(rc, 3), radius_contralateral_mm=round(ri, 3),
                                 radius_ratio=round(rc / ri, 3) if ri > 0 else float("nan")))
            line = "  ".join("g%s %s/%s mm" % (x["generations"], x["radius_collapsed_mm"], x["radius_contralateral_mm"])
                             for x in rows[-len(BANDS):])
            print("%-10s %-8s collapsed/contralateral median radius: %s" % (p, t, line), flush=True)
    if not rows:
        return
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\ncohort median of the radius ratio collapsed / contralateral (bands with >= 50 mm on both sides):")
    for t in TREES:
        out = []
        for lo, hi in BANDS:
            k = "%d-%d" % (lo, hi)
            v = [x["radius_ratio"] for x in rows if x["tree"] == t and x["generations"] == k
                 and x["length_collapsed_mm"] >= 50 and x["length_contralateral_mm"] >= 50]
            out.append("g%s %.2f (n %d, area %.2f)" % (k, np.median(v), len(v), np.median(v) ** 2) if v else "g%s -" % k)
        print("  %-8s %s" % (t, "   ".join(out)))
    print("table: %s" % a.out)


if __name__ == "__main__":
    main()
