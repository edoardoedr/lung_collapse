"""Why does a solve with the wall fail? Newton trace of a Warp / torch core along a load ramp.

    python scripts/wall_diagnose.py --config configs/karl04.json
    python scripts/wall_diagnose.py --config configs/karl04.json --q 0.5 --set solver.wall_update=outer physics.E_Pa=1000
    python scripts/wall_diagnose.py --config configs/karl04.json --from-fit fit --perturb 0.05 0.2

Needs the fem_setup output of the config, and a core built on nodal.py (warp, torch): no GetFEM.
The load is the config's physical one (uniform p/E --q plus its gravity term), or, with
--from-fit RUN, the load of that run (runs/RUN/state.npz). It is reached in --steps increments
from the reference, each warm-started from the previous one; per increment: converged or not,
Newton runs and iterations, wall rounds (wall_update outer), failure reasons, time, contact
points, penetration and the smallest element volume ratio J. For the first failed increment it
prints the Newton iterations of its first attempt (residual, line-search step, points in contact,
deepest gap). With --perturb r ... it then re-solves from the final state with the pressures
perturbed by up to r (relative, per core region), as the fit's trials do. The full trace is
written to output_dir/runs/<run_name>/wall_diagnose.csv.
"""

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eurelaps_lung.fem import fit                                    # noqa: E402
from eurelaps_lung.fem.geometry import WallDistance                  # noqa: E402
from eurelaps_lung.fem.load import LoadModel                         # noqa: E402
from eurelaps_lung.fem.problem import CollapseProblem                # noqa: E402
from eurelaps_lung.fem.solvers import get_solver                     # noqa: E402
from eurelaps_lung.fem.solvers.nodal import NodalSolver              # noqa: E402
from eurelaps_lung.config import load_config                              # noqa: E402

FAILS = ("fail_inverted", "fail_maxit", "fail_linear", "fail_nonfinite", "fail_time", "fail_unsettled")


def min_J(s, U):
    """Smallest det(F) over the tetrahedra (1 = undeformed, <= 0 = inverted)."""
    u = U.reshape(-1, 3)[s.tets]
    D = s.Dm + np.stack([u[:, 1] - u[:, 0], u[:, 2] - u[:, 0], u[:, 3] - u[:, 0]], axis=2)
    return float((np.linalg.det(D) / np.linalg.det(s.Dm)).min())


def first_attempt(trace):
    """Records of the first path tried in a solve (up to the next 'path' event)."""
    out, seen = [], 0
    for r in trace:
        if r["event"] == "path":
            seen += 1
            if seen > 1:
                break
        out.append(r)
    return out


def worst_points(problem, trace, top=6):
    """Surface points that set the wall rounds' gap error (worst point of each round)."""
    w = [(r["worst"], r["change"]) for r in trace if r["event"] == "wall" and r.get("worst", -1) >= 0]
    if not w:
        return
    X = problem.reference
    cl = np.asarray(problem.clamped_points)
    idx = np.array([i for i, _ in w])
    print("\npoints with the largest gap error per wall round (%d rounds; reference position, LPS and RAS):" % len(w))
    print("  %6s %6s %8s %24s %24s %10s" % ("point", "rounds", "max mm", "LPS", "RAS", "to clamp"))
    for i in sorted(set(idx.tolist()), key=lambda i: -(idx == i).sum())[:top]:
        e = max(c for j, c in w if j == i)
        x = X[i]
        d = np.linalg.norm(X[cl] - x, axis=1).min() if len(cl) else np.nan
        print("  %6d %6d %8.2f %24s %24s %8.1f mm" % (i, (idx == i).sum(), e, "(%.1f, %.1f, %.1f)" % tuple(x),
                                                    "(%.1f, %.1f, %.1f)" % (-x[0], -x[1], x[2]), d))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="+", metavar="KEY=VALUE", default=[], help="config overrides as in main_fit.py")
    ap.add_argument("--q", type=float, default=0.2, help="uniform p/E (q0) to reach, with the config's gravity term")
    ap.add_argument("--nu", type=float, default=None, help="default: physics.materials.parenchyma.nu")
    ap.add_argument("--steps", type=int, default=10, help="load increments")
    ap.add_argument("--options", default="{}", help="JSON merged into the core's options")
    ap.add_argument("--from-fit", metavar="RUN", default=None,
                    help="ramp to the load of run RUN (runs/RUN/state.npz: its pressures, body force and nu) "
                         "instead of --q")
    ap.add_argument("--perturb", type=float, nargs="*", default=[],
                    help="after the ramp, solves warm-started from the final state with p/E x (1 + r u), "
                         "u uniform in [-1, 1] per region, for each relative size r given (as the fit's trials)")
    ap.add_argument("--fit-state", action="store_true",
                    help="with --from-fit: no ramp, the perturbed solves start from the state the fit saved "
                         "(state.npz solver_state), as the fit's own trials do")
    ap.add_argument("--trials", type=int, default=3, help="perturbed solves per size (default 3)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config(args.config, args.set)
    ph = cfg.physics
    problem = CollapseProblem.load(cfg.setup_dir / "problem.npz")
    opts = dict(cfg.solver_options(), **json.loads(args.options))
    s = get_solver(cfg.solver.core)(problem, opts)
    if not isinstance(s, NodalSolver):
        raise SystemExit("solver '%s' has no Newton trace: use a warp or torch config" % cfg.solver.core)
    if not problem.has_wall:
        print("note: this fem_setup has no wall")
    wall = WallDistance(problem.wall_points, problem.wall_tris) if problem.has_wall else None

    sign = fit.sign_check(s, problem, cfg.fit.sign_check_q, ph.nu.value)
    nu = ph.nu.value if args.nu is None else args.nu
    model = LoadModel(ph, problem, fit.hilum_position(cfg))
    if args.from_fit:
        b = np.load(cfg.run_dir.parent / args.from_fit / "state.npz")
        labels, q = np.asarray(b["tri_labels"]), sign * np.asarray(b["q"], float)   # q: as the core sees it
        body, body_dir = float(b["body"]), np.asarray(b["body_direction"], float)
        nu = float(b["nu"]) if args.nu is None else args.nu
        src = "run %s (p/E %.2f .. %.2f)" % (args.from_fit, np.abs(q).min(), np.abs(q).max())
    else:
        level = model._level(True, nu_free=False)               # q0 + the config's gravity term
        x = np.array([args.q])
        labels, q, body, body_dir = level.labels, sign * level.q_solver(x), level.body(x), model.body_direction
        src = "q0 %g, %s" % (args.q, fit.describe_load(model, ph))
    K = len(q)
    s.set_regions(labels, K)
    if body:
        s.set_body(body_dir)

    def solve(qq, bb):
        return s.solve(qq, nu, bb) if body else s.solve(qq, nu)

    o = s.options
    print("case %s, core %s, %d core regions, %s, nu %.2f, %d increments | wall_update %s, stiffness %g, eps %g, "
          "settle %g mm, max rounds %d, load_steps %d, warm_substeps %s, max_solve_s %s"
          % (cfg.patient, cfg.solver.core, K, src, nu, args.steps, o["wall_update"], o["wall_stiffness"],
             o["wall_eps"], o["wall_settle_mm"], o["wall_max_updates"], o["load_steps"], o["warm_substeps"],
             o["max_solve_s"]))
    print("%5s %4s %6s %6s %6s %6s %-34s %8s %9s %8s %7s %7s"
          % ("load", "ok", "newton", "iters", "rounds", "paths", "failures (inv/maxit/lin/nan/time/unsettled)",
             "time s", "contact", "pen mm", "max|U|", "min J"))
    rows, failed_trace = [], None
    s.reset()
    if args.fit_state and not args.from_fit:
        raise SystemExit("--fit-state needs --from-fit")
    for k in ([] if args.fit_state else range(1, args.steps + 1)):
        lam = k / args.steps
        s.trace = []
        c0, t0 = s.stats(), time.time()
        Us = solve(q * lam, body * lam)
        dt = time.time() - t0
        c = {key: s.stats()[key] - c0.get(key, 0) for key in s.stats()}
        for r in s.trace:
            rows.append(dict(load=lam, **r))
        fails = "/".join(str(c[f]) for f in FAILS)
        if Us is None:
            print("%4d%% %4s %6d %6d %6d %6d %-34s %8.1f" % (100 * lam, "NO", c["newton_calls"], c["newton_iters"],
                                                            c["wall_updates"], sum(1 for r in s.trace if r["event"] == "path"),
                                                            fails, dt))
            failed_trace = s.trace
            break
        U = s.get_state()
        pen, ncon = np.nan, 0
        if wall is not None:
            d = wall(problem.reference + Us)[0] - problem.wall_allow
            pen, ncon = max(d.max(), 0.0), int((d > -0.5).sum())
        print("%4d%% %4s %6d %6d %6d %6d %-34s %8.1f %9d %8.3f %7.1f %7.3f"
              % (100 * lam, "ok", c["newton_calls"], c["newton_iters"], c["wall_updates"],
                 sum(1 for r in s.trace if r["event"] == "path"), fails, dt, ncon, pen,
                 np.linalg.norm(Us, axis=1).max(), min_J(s, U)))
    s.trace = None

    if args.perturb and failed_trace is None:
        # the fit's situation: a trial near a converged state, warm-started from it with its load
        load = np.where(labels >= 0, q[np.maximum(labels, 0)], np.nan)
        U_base = np.asarray(b["solver_state"], float) if args.fit_state else s.get_state()
        if args.fit_state:
            print("start: the fit's saved state (max|U| %.1f mm, min J %.3f)"
                  % (np.linalg.norm(U_base.reshape(-1, 3), axis=1).max(), min_J(s, U_base)))
        rng = np.random.default_rng(args.seed)
        print("\nperturbed solves from the final state (wall rounds: gap error of each re-linearisation, mm, "
              "first attempt; settled below %g):" % o["wall_settle_mm"])
        print("%7s %5s %4s %8s %6s %-34s  %s" % ("size", "trial", "ok", "time s", "paths",
                                                "failures (inv/maxit/lin/nan/time/unsettled)", "wall rounds"))
        bad = []
        for r in args.perturb:
            for t in range(args.trials):
                qp = q * (1.0 + r * rng.uniform(-1.0, 1.0, K))
                s.set_state(U_base, load, body)
                s.trace = []
                c0, t0 = s.stats(), time.time()
                Us = solve(qp, body)
                dt = time.time() - t0
                c = {key: s.stats()[key] - c0.get(key, 0) for key in s.stats()}
                rounds = [rr["change"] for rr in first_attempt(s.trace) if rr["event"] == "wall"]
                if Us is None:
                    bad.extend(s.trace)
                print("%7.1e %5d %4s %8.1f %6d %-34s  %s%s"
                      % (r, t, "ok" if Us is not None else "NO", dt,
                         sum(1 for rr in s.trace if rr["event"] == "path"), "/".join(str(c[f]) for f in FAILS),
                         " ".join("%.2f" % v for v in rounds[:20]), " ..." if len(rounds) > 20 else ""))
                s.trace = None
        worst_points(problem, bad)

    if failed_trace is not None:
        print("\nfirst attempt of the failed increment:")
        print("  %-6s %4s %12s %12s %8s %4s %8s %10s %8s" % ("event", "it", "|R|_1", "criterion", "alpha", "ls",
                                                             "contact", "max gap", "max|U|"))
        for r in first_attempt(failed_trace):
            e = r["event"]
            if e == "iter":
                print("  %-6s %4d %12.4e %12.4e %8s %4d %8s %10s %8.1f"
                      % (e, r["it"], r["res"], r["crit"], "-" if r["alpha"] is None else "%.3g" % r["alpha"],
                         r["n_ls"], r.get("n_contact", "-"),
                         "%.3f" % r["max_gap"] if "max_gap" in r else "-", r["max_u"]))
            elif e == "wall":
                print("  %-6s      wall re-linearised, gap of the previous linearisation off by %.3f mm near the wall" % (e, r["change"]))
            elif e == "fail":
                print("  %-6s      %s" % (e, r["reason"]))
            elif e == "step" and "at" in r:
                print("  %-6s      to %.4f of the path (step %.4f)" % (e, r["at"], r["size"]))
            elif e == "step":
                print("  %-6s      sub-step %d of %d" % (e, r["step"], r["of"]))
            elif e == "path":
                print("  %-6s      %s, %d step(s)" % (e, "from the last converged state" if r["warm"] else
                                                     "ramp from the reference", r["steps"]))
        worst_points(problem, failed_trace)
        paths = [r for r in failed_trace if r["event"] in ("path", "fail")]
        print("\nall attempts of the failed increment:")
        for r in paths:
            print("  " + ("%s, %d step(s)" % ("warm" if r["warm"] else "from zero", r["steps"]) if r["event"] == "path"
                          else "   -> failed: %s" % r["reason"]))

    out = cfg.run_dir / "wall_diagnose.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("\ntrace: %s" % out)


if __name__ == "__main__":
    main()
