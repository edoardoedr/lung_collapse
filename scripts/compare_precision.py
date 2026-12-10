"""float32 (or another device) against float64: the same forward solve with the torch core in two
precisions, to measure the error of a float32 assembly before running fits with it.

    python scripts/compare_precision.py --config configs/karl04.json --from-fit fitE_on003
    python scripts/compare_precision.py --config configs/karl04.json --from-fit fitE_on003 --device cpu --tol 1e-5 1e-4
    python scripts/compare_precision.py --config configs/karl04.json --from-fit fitE_on003 --device mps --ref-device cpu --jacobian

The load is that of run RUN (runs/RUN/state.npz: pressures, body force, nu), solved from rest by
the reference (dtype float64, --ref-device) and then, for each newton_tol of --tol, by the test core
(dtype --dtype, --device). Per solve: converged, Newton iterations, assembly / linear-solve time,
the Newton residual of its last iterations (the rounding floor of the test precision), and against
the reference: the surface displacement difference (max, mean, mm), the volume ratio, and the
float64 residual |R|_1 of the test solution (how far from equilibrium it really is). --jacobian also
compares the fit Jacobian dU/dq (relative Frobenius difference): what the fit's steps are made of.
One line per solve goes to output_dir/runs/<run_name>/compare_precision.json.

Torch core only (the dtype option); other solver options as in the config (--set to override).
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eurelaps_lung.config import load_config                         # noqa: E402
from eurelaps_lung.fem.problem import CollapseProblem                # noqa: E402
from eurelaps_lung.fem.solvers import get_solver                     # noqa: E402

FAILS = ("fail_inverted", "fail_maxit", "fail_linear", "fail_nonfinite", "fail_time", "fail_unsettled")


def signed_volume(X, tris):
    a, b, c = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def run(problem, opts, load, label, jacobian=False):
    """One solve from rest: (record, surface displacement or None, solver, Jacobian or None)."""
    labels, q, body, body_dir, nu = load
    t0 = time.time()
    s = get_solver("torch")(problem, opts)
    setup_s = time.time() - t0
    s.set_regions(labels, len(q))
    if body:
        s.set_body(body_dir)
    s.trace = []
    t0 = time.time()
    Us = s.solve(q, nu, body) if body else s.solve(q, nu)
    solve_s = time.time() - t0
    st = s.stats()
    it = [r for r in s.trace if r["event"] == "iter"]
    rec = dict(label=label, dtype=s.options["dtype"], device=str(s.fem.device), linear_solver=s.lin.backend,
               newton_tol=s.options["newton_tol"],                    # float32: raised to >= 1e-6 by the core converged=Us is not None, setup_s=round(setup_s, 2),
               solve_s=round(solve_s, 2), newton_calls=st["newton_calls"], newton_iters=st["newton_iters"],
               assembly_s=st["assembly_s"], assemblies=st["assemblies"], linear_s=st["linear_s"],
               core_s=st["core_s"], csr_s=st["csr_s"], wall_field_s=st["wall_field_s"], barrier_s=st["barrier_s"],
               linear_solves=st["linear_solves"], fails={k: st[k] for k in FAILS if st[k]},
               last_res=[float("%.3g" % r["res"]) for r in it[-4:]],
               last_crit=[float("%.3g" % r["crit"]) for r in it[-4:]])
    J = None
    if jacobian and Us is not None:
        t0 = time.time()
        J = s.jacobian(q, nu, with_nu=False, with_body=bool(body)) if body else s.jacobian(q, nu)
        rec["jacobian_s"] = round(time.time() - t0, 2)
    return rec, Us, s, J


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--from-fit", metavar="RUN", required=True, help="run whose load is solved (runs/RUN/state.npz)")
    ap.add_argument("--set", nargs="+", metavar="KEY=VALUE", default=[], help="config overrides as in main_fit.py")
    ap.add_argument("--dtype", default="float32", help="dtype of the test core (default float32)")
    ap.add_argument("--device", default=None, help="device of the test core (default: the config's)")
    ap.add_argument("--ref-device", default=None, help="device of the float64 reference (default: the config's; "
                                                       "on a Mac: cpu)")
    ap.add_argument("--tol", type=float, nargs="+", default=[1e-5, 1e-4],
                    help="newton_tol values for the test core (default 1e-5 1e-4)")
    ap.add_argument("--maxit", type=int, default=None, help="newton_maxit of the test core (default: the config's)")
    ap.add_argument("--jacobian", action="store_true", help="also compare the fit Jacobian dU/dq")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config(args.config, args.set)
    if cfg.solver.core != "torch":
        raise SystemExit("compare_precision needs a torch config (solver.core = torch, not %s)" % cfg.solver.core)
    problem = CollapseProblem.load(cfg.setup_dir / "problem.npz")
    b = np.load(cfg.run_dir.parent / args.from_fit / "state.npz")
    sign = float(b["pressure_sign"]) if "pressure_sign" in b.files else 1.0
    load = (np.asarray(b["tri_labels"]), sign * np.asarray(b["q"], float), float(b["body"]),
            np.asarray(b["body_direction"], float), float(b["nu"]))

    base = cfg.solver_options()
    ref_opts = dict(base, dtype="float64", max_solve_s=None)
    if args.ref_device:
        ref_opts["device"] = args.ref_device
    tris = problem.tris
    v_ref0 = signed_volume(problem.reference, tris)
    print("case %s, load of run %s (%d regions, body %g, nu %.2f); reference float64 newton_tol %g"
          % (cfg.patient, args.from_fit, len(load[1]), load[2], load[4], ref_opts["newton_tol"]))

    recs = []
    ref, U_ref, s_ref, J_ref = run(problem, ref_opts, load, "reference", args.jacobian)
    if U_ref is None:
        raise SystemExit("the float64 reference did not converge: %s" % ref["fails"])
    ref["volume_ratio"] = signed_volume(problem.reference + U_ref, tris) / v_ref0
    recs.append(ref)
    f = s_ref.free

    def true_residual(U_full):
        """float64 |R|_1 on the free dofs at U_full, with the reference's load (its last solve)."""
        R, _ = s_ref._assemble_at(U_full, False)
        return float(np.abs(R[f]).sum()) if R is not None else float("nan")

    ref["residual64"] = true_residual(s_ref.U)
    for tol in args.tol:
        opts = dict(base, dtype=args.dtype, newton_tol=tol, max_solve_s=None)
        if args.device:
            opts["device"] = args.device
        if args.maxit:
            opts["newton_maxit"] = args.maxit
        rec, Us, s, J = run(problem, opts, load, "test", args.jacobian)
        if Us is not None:
            d = np.linalg.norm(Us - U_ref, axis=1)
            rec.update(max_diff_mm=float(d.max()), mean_diff_mm=float(d.mean()),
                       volume_ratio=signed_volume(problem.reference + Us, tris) / v_ref0,
                       residual64=true_residual(s.U))
            rec["volume_ratio_diff"] = rec["volume_ratio"] - ref["volume_ratio"]
            if J is not None and J_ref is not None:
                rec["jacobian_rel_diff"] = float(np.linalg.norm(J - J_ref) / np.linalg.norm(J_ref))
        recs.append(rec)

    print("\n%-9s %-7s %-6s %7s %4s %6s %7s %8s %8s %9s %9s %10s %10s %9s"
          % ("core", "dtype", "device", "tol", "ok", "iters", "solve s", "assem s", "linear s", "max mm",
             "mean mm", "vol ratio", "|R|_1 f64", "jac rel"))
    for r in recs:
        print("%-9s %-7s %-6s %7.0e %4s %6d %7.1f %8.1f %8.1f %9s %9s %10s %10s %9s"
              % (r["label"], r["dtype"], r["device"], r["newton_tol"], "yes" if r["converged"] else "NO",
                 r["newton_iters"], r["solve_s"], r["assembly_s"], r["linear_s"],
                 "%.2e" % r["max_diff_mm"] if "max_diff_mm" in r else "-",
                 "%.2e" % r["mean_diff_mm"] if "mean_diff_mm" in r else "-",
                 "%.6f" % r["volume_ratio"] if "volume_ratio" in r else "-",
                 "%.2e" % r["residual64"] if "residual64" in r else "-",
                 "%.1e" % r["jacobian_rel_diff"] if "jacobian_rel_diff" in r else "-"))
    for r in recs:
        print("  %s %s tol %.0e: last Newton |R|_1 %s, crit %s%s"
              % (r["label"], r["dtype"], r["newton_tol"], r["last_res"], r["last_crit"],
                 ", failures %s" % r["fails"] if r["fails"] else ""))
    print("\nwhere the time goes (s; per assembly ms; core = torch compute + copy to the host, csr = sparse "
          "tangent, wall = smooth-field wall, barrier = compression barrier, other = body force and copies):")
    print("%-9s %-7s %7s %6s %7s %7s %7s %7s %7s %7s %8s"
          % ("core", "dtype", "tol", "assem", "core", "csr", "wall", "barrier", "other", "linear", "ms/assem"))
    for r in recs:
        other = r["assembly_s"] - r["core_s"] - r["csr_s"] - r["wall_field_s"] - r["barrier_s"]
        print("%-9s %-7s %7.0e %6d %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f %8.1f"
              % (r["label"], r["dtype"], r["newton_tol"], r["assemblies"], r["core_s"], r["csr_s"],
                 r["wall_field_s"], r["barrier_s"], other, r["linear_s"],
                 1000 * r["assembly_s"] / max(1, r["assemblies"])))
    out = cfg.run_dir / "compare_precision.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(recs, indent=1))
    print("\nwritten %s" % out)


if __name__ == "__main__":
    main()
