"""Compression of the trees in fitted runs: volume ratio J of the trees' tetrahedra against the parenchyma's.

Per run: J = det F of each tetrahedron from the run's nodal displacement (state.npz solver_state) on the setup's
mesh (fem/setup_accurate/problem.npz, else fem/setup/: nodes, tets, tet_label: 0 parenchyma, k = config.STRUCTURES[k - 1]); per label the
volume-weighted median J and the tetrahedra / volume of the label. To compare with the lumen area ratio
measured on the CT (scripts/tree_radius_ratio.py: (radius collapsed / contralateral)^2), keeping in mind that
J also holds the axial shortening and that a tetrahedron of a tree at 3.5 mm holds parenchyma too.

Server:
  python scripts/tree_compression.py --roots .../FEM_v4_vessels_HD .../FEM_v4_vessels_CZ
      --runs fitE_v4 fitE_vessels_r3 fitE_vessels_r10 ... [--patients ...] [--out analysis/tree_compression.csv]
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eurelaps_lung.config import STRUCTURES  # noqa: E402

NAMES = {0: "parenchyma", **{k + 1: s for k, s in enumerate(STRUCTURES)}}


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True, help="folders of cases (output_dir of each patient)")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--patients", nargs="*")
    ap.add_argument("--out", default="analysis/tree_compression.csv")
    a = ap.parse_args()
    rows = []
    for root in a.roots:
        for case in sorted(Path(root).iterdir()):
            if a.patients and case.name not in a.patients:
                continue
            # the model with structures keeps its setup in fem/setup_accurate (setup_accurate.py), the fast one in fem/setup
            setup = next((f for f in (case / "fem" / "setup_accurate" / "problem.npz", case / "fem" / "setup" / "problem.npz")
                          if f.is_file()), None)
            if setup is None:
                if a.patients:
                    print("%s: no problem.npz in fem/setup_accurate or fem/setup, skipped" % case.name)
                continue
            with np.load(setup) as d:
                X, tets = d["nodes"], d["tets"]
                lab = d["tet_label"] if "tet_label" in d and len(d["tet_label"]) == len(d["tets"]) \
                    else np.zeros(len(tets), np.int8)
            a_, b_, c_, d_ = (X[tets[:, k]] for k in range(4))
            D0 = np.stack([b_ - a_, c_ - a_, d_ - a_], axis=2)
            V0 = np.abs(np.linalg.det(D0)) / 6.0
            for run in a.runs:
                st = case / "runs" / run / "state.npz"
                if not st.is_file():
                    print("%-10s %-18s no run" % (case.name, run))
                    continue
                with np.load(st) as s:
                    if "solver_state" not in s:
                        print("%s %s: no nodal state" % (case.name, run))
                        continue
                    U = np.asarray(s["solver_state"], float).reshape(-1, 3)
                if len(U) != len(X):
                    print("%s %s: state of another mesh (%d nodes, setup %d)" % (case.name, run, len(U), len(X)))
                    continue
                x = X + U
                a1, b1, c1, d1 = (x[tets[:, k]] for k in range(4))
                J = np.linalg.det(np.stack([b1 - a1, c1 - a1, d1 - a1], axis=2)) / np.linalg.det(D0)
                row = dict(patient=case.name, run=run)
                parts = []
                for k in sorted(set(np.unique(lab).tolist()) | {0}):
                    m = lab == k
                    if not m.any():
                        continue
                    n = NAMES.get(int(k), str(k))
                    row["%s_tets" % n] = int(m.sum())
                    row["%s_volume_mL" % n] = round(float(V0[m].sum() / 1000.0), 2)
                    row["%s_J" % n] = round(wmedian(J[m], V0[m]), 4)
                    parts.append("%s J %.3f (%d tets, %.1f mL)" % (n, row["%s_J" % n], m.sum(), V0[m].sum() / 1000.0))
                rows.append(row)
                print("%-10s %-18s %s" % (case.name, run, "; ".join(parts)), flush=True)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print("table: %s" % a.out)


if __name__ == "__main__":
    main()
