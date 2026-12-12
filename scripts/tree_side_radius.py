"""Calibre of the trees per generation and side, from the centrelines alone (no surfaces).

Each tree of the thalweg pipeline has supporting_files/05_branch_tree_topology.json (branches with generation,
length, avg_radius, blanked; parent -> child edges) and 05_branch_tree.vtk (the lines, cell data GroupIds:
where each branch lies). The side of a branch is the side of its first-generation ancestor (main bronchus,
left / right pulmonary artery, ...): the sign of that ancestor's subtree mean x against the root's x (LPS:
+x = the patient's left); ancestors within `--mid-mm` of the root are left unassigned. Per tree, generation and
side: branches, length, length-weighted median radius.

Two uses:
  * the pneumothorax cohort (configs/*.json, HD / CZ haversack centrelines): radius of the collapsed side
    against the contralateral side at the same generation;
  * CTs with both lungs inflated (Luna16, IDC; TotalSegmentator centrelines): the normal left / right ratio
    per generation, which corrects the cohort's ratio for the anatomy (the left lung is smaller):
        corrected = (collapsed / contralateral)_cohort / (same sides)_inflated

Mac, env lungct, NAS mounted:
  python scripts/tree_side_radius.py [--max-inflated 150] [--out analysis/tree_side_radius.csv] [--cache DIR]
Each case is cached (--cache, default analysis/tree_side_cache/<dataset>/<case>.json): an interrupted run
resumes where it stopped (the NAS reads are the slow part).
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAS = "/Volumes/bims-data/LungCollapseProject/Datasets"
TREES = {"airways": "final_export_airways", "arteries": "final_export_artery", "veins": "final_export_veins"}
COHORT = {"HD": "HD_dataset/centerlines_HD_thalweg_wall_haversack_2026-12",
          "CZ": "CZ_dataset/centerlines_CZ_thalweg_wall_haversack_2026-12"}
INFLATED = {"Luna16": "Luna16_dataset/centerlines_Luna16_thalweg_wall_2026-12",
            "IDC_spie": "IDC_dataset/centerlines_spie_aapm_lung_ct_challenge_thalweg_wall_2026-12",
            "IDC_nsclc": "IDC_dataset/centerlines_nsclc_radiogenomics_thalweg_wall_2026-12",
            "IDC_pd1": "IDC_dataset/centerlines_anti_pd_1_lung_thalweg_wall_2026-12"}
GEN_MAX = 12


def group_x(vtk_path):
    """Mean x and number of points of each branch (GroupIds) of a branch-tree file."""
    import pyvista as pv
    tr = pv.read(vtk_path)
    gid = np.asarray(tr.cell_data["GroupIds"])
    lines, i, c = tr.lines, 0, 0
    sx, n = defaultdict(float), defaultdict(int)
    X = np.asarray(tr.points)[:, 0]
    while i < len(lines):
        k = lines[i]
        ids = lines[i + 1:i + 1 + k]
        i += k + 1
        sx[int(gid[c])] += float(X[ids].sum())
        n[int(gid[c])] += int(k)
        c += 1
    return {g: sx[g] / n[g] for g in n}


def branch_sides(topo, gx, mid_mm):
    """{branch id: 'L' / 'R'} for the unblanked branches of generation >= 1. The topology may hold cycles (veins
    reached from two parents) and edges to branches missing from its nodes: every walk keeps a visited set and
    skips unknown branches."""
    nodes = {int(k): v for k, v in topo["nodes"].items()}
    children = defaultdict(list)
    for e in topo["edges"]:
        c = int(e["child"])
        if c in nodes:
            children[int(e["parent"])].append(c)

    side = {}
    for root in topo["roots"]:
        root = int(root)
        if root not in gx or root not in nodes:
            continue
        x0 = gx[root]
        first, stack, seen = [], list(children[root]), {root}    # first unblanked descendants of generation >= 1
        while stack:
            b = stack.pop()
            if b in seen:
                continue
            seen.add(b)
            if nodes[b]["blanked"] or nodes[b]["generation"] < 1:
                stack.extend(children[b])
            else:
                first.append(b)
        # each branch belongs to the nearest first branch (breadth-first from all of them at once): with a cycle,
        # a subtree walk would cross into the other side
        owner = {f: f for f in first if f not in side}
        queue = list(owner)
        while queue:
            nxt = []
            for b in queue:
                for c in children[b]:
                    if c not in owner and c not in side and c != root:
                        owner[c] = owner[b]
                        nxt.append(c)
            queue = nxt
        groups = defaultdict(list)
        for b, f in owner.items():
            if b in gx and not nodes[b]["blanked"]:
                groups[f].append(b)
        for f, sub in groups.items():
            w = np.array([nodes[b]["length"] for b in sub])
            if w.sum() <= 0:
                continue
            xm = float(np.dot(w, [gx[b] for b in sub]) / w.sum())
            if abs(xm - x0) < mid_mm:
                continue
            s_ = "L" if xm > x0 else "R"
            for b in sub:
                side[b] = s_
    return side, nodes


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def cached_rows(cache, dataset, case, folder, mid_mm):
    """case_rows, read from / written to the cache folder."""
    f = os.path.join(cache, os.path.basename(os.path.dirname(folder)), case + ".json")   # per centreline folder
    if os.path.isfile(f):
        rows = json.load(open(f))
        if all("branch_length_mm" in r for r in rows):           # older cache files lack it: read again
            return rows
    rows = case_rows(dataset, case, folder, mid_mm)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(rows, open(f + ".tmp", "w"))
    os.replace(f + ".tmp", f)
    return rows


def case_rows(dataset, case, folder, mid_mm):
    rows = []
    for t, d in TREES.items():
        sup = os.path.join(folder, d, "supporting_files")
        fj, fv = os.path.join(sup, "05_branch_tree_topology.json"), os.path.join(sup, "05_branch_tree.vtk")
        if not (os.path.isfile(fj) and os.path.isfile(fv)):
            continue
        try:
            topo = json.load(open(fj))
            side, nodes = branch_sides(topo, group_x(fv), mid_mm)
        except Exception as e:                                   # a broken file: skip the tree, not the run
            print("  %s %s %s: %s" % (dataset, case, t, e))
            continue
        acc = defaultdict(list)
        for b, s in side.items():
            g = int(nodes[b]["generation"])
            if 1 <= g <= GEN_MAX and nodes[b]["avg_radius"] > 0:
                acc[(g, s)].append((nodes[b]["avg_radius"], nodes[b]["length"]))
        for (g, s), v in sorted(acc.items()):
            r, L = np.array(v).T
            rows.append(dict(dataset=dataset, case=case, tree=t, generation=g, side=s, branches=len(v),
                             length_mm=round(float(L.sum()), 1), radius_mm=round(wmedian(r, L), 3),
                             branch_length_mm=round(float(np.median(L)), 2)))
    return rows


def ratios(rows, num_side, min_len, key="radius_mm"):
    """{(tree, generation): [ratio of `key`, num / other side, per case]}; num_side(case) -> 'L' / 'R' / None."""
    by = defaultdict(dict)
    for r in rows:
        by[(r["dataset"], r["case"], r["tree"], r["generation"])][r["side"]] = r
    out = defaultdict(list)
    for (ds, case, t, g), s in by.items():
        a = num_side(case)
        if a is None or "L" not in s or "R" not in s:
            continue
        b = "R" if a == "L" else "L"
        if s[a]["length_mm"] >= min_len and s[b]["length_mm"] >= min_len:
            out[(t, g)].append(s[a][key] / s[b][key])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nas", default=NAS)
    ap.add_argument("--max-inflated", type=int, default=150, help="cases per inflated dataset (0 = all)")
    ap.add_argument("--mid-mm", type=float, default=15.0)
    ap.add_argument("--gen-max", type=int, default=8, help="generations in the summary (the cache keeps 1-%d)" % GEN_MAX)
    ap.add_argument("--min-length", type=float, default=20.0, help="mm of centreline per side and generation")
    ap.add_argument("--out", default=os.path.join(REPO, "analysis", "tree_side_radius.csv"))
    ap.add_argument("--cache", default=os.path.join(REPO, "analysis", "tree_side_cache"))
    a = ap.parse_args()

    collapsed_side = {}
    for f in sorted(glob.glob(os.path.join(REPO, "configs", "*.json"))):
        c = json.load(open(f))
        name = c["inputs"]["inflated"].lower()
        collapsed_side[c["patient"]] = "L" if "left" in name else "R" if "right" in name else None
    rows = []
    for ds, sub in COHORT.items():
        for p in sorted(collapsed_side):
            folder = os.path.join(a.nas, sub, p)
            if os.path.isdir(folder):
                rows += cached_rows(a.cache, ds, p, folder, a.mid_mm)
                print("cohort %s %s (collapsed %s)" % (ds, p, collapsed_side[p]), flush=True)
    for ds, sub in INFLATED.items():
        root = os.path.join(a.nas, sub)
        if not os.path.isdir(root):
            continue
        cases = sorted(os.listdir(root))
        if a.max_inflated:
            cases = cases[:a.max_inflated]
        n0 = len(rows)
        for k, case in enumerate(cases):
            rows += cached_rows(a.cache, ds, case, os.path.join(root, case), a.mid_mm)
            if (k + 1) % 25 == 0:
                print("%s: %d / %d cases" % (ds, k + 1, len(cases)), flush=True)
        print("%s: %d cases, %d rows" % (ds, len(cases), len(rows) - n0), flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    infl = [r for r in rows if r["dataset"] not in COHORT]
    G = a.gen_max
    per_case = {}
    for key, what in (("radius_mm", "radius"), ("branch_length_mm", "median branch length")):
        cohort = ratios([r for r in rows if r["dataset"] in COHORT], lambda c: collapsed_side.get(c), a.min_length, key)
        normal_LR = ratios(infl, lambda c: "L", a.min_length, key)
        corrected = defaultdict(dict)          # (tree, generation) -> {cohort case: corrected ratio}
        for t in TREES:
            for g in range(1, G + 1):
                n = normal_LR.get((t, g), [])
                if not n:
                    continue
                nm = np.median(n)
                by = defaultdict(dict)
                for r in rows:
                    if r["dataset"] in COHORT and r["tree"] == t and r["generation"] == g:
                        by[r["case"]][r["side"]] = r
                for case, s in by.items():
                    a_ = collapsed_side.get(case)
                    if a_ is None or "L" not in s or "R" not in s:
                        continue
                    b_ = "R" if a_ == "L" else "L"
                    if s[a_]["length_mm"] < a.min_length or s[b_]["length_mm"] < a.min_length:
                        continue
                    raw = s[a_][key] / s[b_][key]
                    # normal L/R of the same sides: left collapsed -> / (L/R), right collapsed -> x (L/R)
                    corrected[(t, g)][case] = raw / nm if a_ == "L" else raw * nm

        print("\n===== %s ratio per generation (1-%d): median over cases [n]" % (what, G))
        print("  cohort = collapsed / contralateral side; normal L/R = inflated CTs, left / right;")
        print("  corrected = each cohort case divided by the normal ratio of the same sides")
        for t in TREES:
            print("\n%s" % t)
            print("  gen   cohort       normal L/R     corrected")
            for g in range(1, G + 1):
                c, n, k = cohort.get((t, g), []), normal_LR.get((t, g), []), list(corrected[(t, g)].values())
                if not c:
                    continue
                print("  %3d   %.2f [%2d]    %.2f [%3d]     %.2f [%2d]" % (
                    g, np.median(c), len(c), np.median(n) if n else float("nan"), len(n),
                    np.median(k) if k else float("nan"), len(k)))
        per_case[key] = {(case, t): np.median(v) for t in TREES for case in collapsed_side
                         for v in [[corrected[(t, g)][case] for g in range(1, G + 1) if case in corrected[(t, g)]]] if v}

    print("\n===== per patient: median over generations 1-%d of the corrected ratios (each generation one vote)" % G)
    print("  r = radius, l = median branch length; J ~ r^2 l (lumen volume ratio)")
    print("  %-11s %s" % ("patient", "".join("%-22s" % t for t in TREES)))
    acc = {t: [] for t in TREES}
    for case in sorted(collapsed_side):
        cells = []
        for t in TREES:
            r, l = per_case["radius_mm"].get((case, t)), per_case["branch_length_mm"].get((case, t))
            if r is None or l is None:
                cells.append("-")
                continue
            acc[t].append((r, l, r * r * l))
            cells.append("r %.2f l %.2f J %.2f" % (r, l, r * r * l))
        if any(c != "-" for c in cells):
            print("  %-11s %s" % (case, "".join("%-22s" % c for c in cells)))
    print("  %-11s %s" % ("median", "".join("%-22s" % ("r %.2f l %.2f J %.2f" % tuple(np.median(np.array(v), axis=0))
                                                       if v else "-") for v in acc.values())))
    print("\ntable: %s" % a.out)


if __name__ == "__main__":
    main()
