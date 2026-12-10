"""Compare two runs of the same patient, e.g. one code version against another (regression check).

    python scripts/compare_runs.py RUN_DIR_A RUN_DIR_B [--tol 0]
    python scripts/compare_runs.py --roots /home/jovyan/Dataset_Lungs/{HD_dataset/FEM_v3_HD,CZ_dataset/FEM_v3_CZ} --runs reg_main reg_dr

A run dir is output_dir/runs/<run_name>/. With --roots, every case folder (<root>/<case>/runs/) holding both
runs is compared. Per pair:
  state.npz       every array: max absolute difference (surface_displacement = the collapsed surface, mm)
  summary.json    every number (nested keys joined by '.'): difference; texts that differ; keys in one only.
                  Not compared: wall-clock times, run names, input / output paths (IGNORE)
  *.csv           (the run's and sequence/'s: tumour_track.csv ...): max difference per column
  sequence/       the file names
Exit code 0 when every difference is within --tol (default 0: bit-identical), 1 otherwise.
numpy only (Mac or server).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

# keys (last part of the dotted name) that may differ between two identical computations
IGNORE = re.compile(r"(^|\.)(run_name|elapsed_min|source|file|path|run_dir|output_dir|config|log)$|_s$|(^|\.)times\.")


def flatten(d, prefix=""):
    """{dotted key: leaf} of nested dicts; lists of numbers stay one leaf."""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, "%s.%s" % (prefix, k) if prefix else str(k)))
    else:
        out[prefix] = d
    return out


def _numeric(v):
    """v as a float array, or None when it is not numbers (bool counts as a number)."""
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None
    return a if a.dtype.kind == "f" else None


class Report:
    def __init__(self, tol):
        self.tol, self.lines, self.bad = tol, [], 0

    def diff(self, what, d, extra=""):
        flag = d > self.tol or not np.isfinite(d)
        self.bad += flag
        self.lines.append("%s %-55s %.3e%s" % ("DIFF" if flag else "  ok", what, d, extra))

    def note(self, what, text, bad=True):
        self.bad += bad
        self.lines.append("%s %-55s %s" % ("DIFF" if bad else "    ", what, text))


def compare_state(a, b, rep):
    fa, fb = a / "state.npz", b / "state.npz"
    if not (fa.is_file() and fb.is_file()):
        rep.note("state.npz", "missing in %s" % ("A" if not fa.is_file() else "B"))
        return
    A, B = np.load(fa, allow_pickle=True), np.load(fb, allow_pickle=True)
    for k in sorted(set(A.files) | set(B.files)):
        if k not in A.files or k not in B.files:
            rep.note("state." + k, "only in %s" % ("A" if k in A.files else "B"))
            continue
        x, y = np.asarray(A[k]), np.asarray(B[k])
        if x.shape != y.shape:
            rep.note("state." + k, "shape %s vs %s" % (x.shape, y.shape))
            continue
        if x.dtype.kind not in "biuf" or y.dtype.kind not in "biuf":
            rep.note("state." + k, "differs" if not np.array_equal(x, y) else "same", bad=not np.array_equal(x, y))
            continue
        d = float(np.max(np.abs(x.astype(float) - y.astype(float)))) if x.size else 0.0
        extra = ""
        if k == "surface_displacement" and x.size:
            extra = "  (mm; mean %.3e)" % float(np.linalg.norm(x - y, axis=1).mean())
        rep.diff("state." + k, d, extra)


def compare_summary(a, b, rep):
    fa, fb = a / "summary.json", b / "summary.json"
    if not (fa.is_file() and fb.is_file()):
        rep.note("summary.json", "missing in %s" % ("A" if not fa.is_file() else "B"))
        return
    A, B = flatten(json.loads(fa.read_text())), flatten(json.loads(fb.read_text()))
    for k in sorted(set(A) | set(B)):
        if IGNORE.search(k):
            continue
        if k not in A or k not in B:
            rep.note(k, "only in %s: %s" % ("A" if k in A else "B", json.dumps(A.get(k, B.get(k)))[:80]))
            continue
        x, y = _numeric(A[k]), _numeric(B[k])
        if x is not None and y is not None and x.shape == y.shape:
            d = float(np.max(np.abs(x - y))) if x.size else 0.0
            if np.isnan(x).any() or np.isnan(y).any():
                d = 0.0 if np.array_equal(np.isnan(x), np.isnan(y)) and np.allclose(
                    x[~np.isnan(x)], y[~np.isnan(y)], rtol=0, atol=rep.tol) else float("inf")
            if d or k in ("collapse_percent", "assd_mm", "physics.E_Pa", "physics.p0_Pa", "physics.q0", "solves",
                          "solver_stats.newton_iters"):
                rep.diff(k, d, "  (A %s, B %s)" % (_short(A[k]), _short(B[k])))
        elif A[k] != B[k]:
            rep.note(k, "%s vs %s" % (_short(A[k]), _short(B[k])))


def _short(v):
    s = json.dumps(v)
    return s if len(s) <= 40 else s[:37] + "..."


def read_csv(path):
    with open(path) as f:
        head = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]
    return head, np.array(rows, dtype=float).reshape(len(rows), len(head))


def compare_csvs(a, b, rep):
    names = sorted({p.relative_to(a).as_posix() for p in list(a.glob("*.csv")) + list(a.glob("sequence/*.csv"))}
                   | {p.relative_to(b).as_posix() for p in list(b.glob("*.csv")) + list(b.glob("sequence/*.csv"))})
    for n in names:
        if not ((a / n).is_file() and (b / n).is_file()):
            rep.note(n, "only in %s" % ("A" if (a / n).is_file() else "B"))
            continue
        ha, xa = read_csv(a / n)
        hb, xb = read_csv(b / n)
        if ha != hb or xa.shape != xb.shape:
            rep.note(n, "columns or rows differ (%s vs %s)" % (xa.shape, xb.shape))
            continue
        d = np.abs(xa - xb).max(0) if len(xa) else np.zeros(len(ha))
        worst = int(np.argmax(d)) if len(d) else 0
        rep.diff(n, float(d.max()) if len(d) else 0.0, "  (worst column %s)" % ha[worst] if len(d) and d.max() else "")


def compare_sequence(a, b, rep):
    sa, sb = a / "sequence", b / "sequence"
    if not (sa.is_dir() or sb.is_dir()):
        return
    fa = {p.name for p in sa.glob("*")} if sa.is_dir() else set()
    fb = {p.name for p in sb.glob("*")} if sb.is_dir() else set()
    only = sorted(fa ^ fb)
    if only:
        rep.note("sequence/", "%d files in one only, e.g. %s" % (len(only), ", ".join(only[:4])))
    else:
        rep.note("sequence/", "%d files, same names" % len(fa), bad=False)


def compare(a, b, tol):
    rep = Report(tol)
    compare_state(a, b, rep)
    compare_summary(a, b, rep)
    compare_csvs(a, b, rep)
    compare_sequence(a, b, rep)
    return rep


def pairs(args):
    if args.roots:
        if not args.runs or len(args.runs) != 2:
            sys.exit("--roots needs --runs A B")
        out = []
        for root in args.roots:
            for case in sorted(Path(root).iterdir()):
                a, b = case / "runs" / args.runs[0], case / "runs" / args.runs[1]
                if a.is_dir() and b.is_dir():
                    out.append((case.name, a, b))
                elif a.is_dir() or b.is_dir():
                    print("%s: only %s" % (case.name, a.name if a.is_dir() else b.name))
        return out
    if len(args.dirs) != 2:
        sys.exit("give two run folders, or --roots ... --runs A B")
    a, b = map(Path, args.dirs)
    return [("%s vs %s" % (a, b), a, b)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="*", help="two run folders (output_dir/runs/<run_name>)")
    ap.add_argument("--roots", nargs="+", help="folders of case folders (<root>/<case>/runs/...)")
    ap.add_argument("--runs", nargs=2, metavar=("A", "B"), help="the two run names, with --roots")
    ap.add_argument("--tol", type=float, default=0.0, help="largest difference accepted (default 0: identical)")
    ap.add_argument("--quiet", action="store_true", help="only the differences beyond --tol and the verdicts")
    args = ap.parse_args(argv)
    todo = pairs(args)
    if not todo:
        sys.exit("no pair of runs found")
    n_bad = 0
    for name, a, b in todo:
        rep = compare(a, b, args.tol)
        n_bad += bool(rep.bad)
        print("== %s: %s" % (name, "IDENTICAL" if not rep.bad and args.tol == 0 else
                               "within %g" % args.tol if not rep.bad else "%d DIFFERENCES" % rep.bad))
        for line in rep.lines:
            if not args.quiet or line.startswith("DIFF"):
                print("   " + line)
    print("%d of %d pairs differ (tol %g)" % (n_bad, len(todo), args.tol))
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
