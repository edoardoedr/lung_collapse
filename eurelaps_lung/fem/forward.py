"""collapse step: the forward run. Every physics parameter is given in the config and the
inflated lung is collapsed with them; no collapsed lung is needed (with one, the errors against
it are reported).

The uniform pressure is given as physics.collapse q0 (p/E), p0_Pa, or volume_ratio: with the
latter, q0 is searched so that V_collapsed / V_inflated has that value (the volume decreases
monotonically with q0: secant steps inside a bracket, each solve warm-started from the last one).
When every solve from rest fails (a large gravity slope: a low E), the search is continued in E
(find_q0_by_continuation): first at a stiffer E, then the slope stepped up to the given one, warm-started.

Output: output_dir/runs/<run_name>/ (results.py) and, with collapse.sequence_frames > 0, the
collapse sequence (sequence.py).
"""

import logging
import time

import numpy as np

from .fit import describe_load, hilum_position, make_solver, sign_check, timeout_error
from .geometry import signed_volume
from .load import LoadModel
from .problem import CollapseProblem
from .results import write_run
from .sequence import make_sequence
from . import structures

log = logging.getLogger(__name__)


def run(cfg):
    problem = CollapseProblem.load(cfg.setup_dir / "problem.npz")
    structures.load(cfg, problem)                               # the tumour: checked before solving
    ph, fc = cfg.physics, cfg.collapse
    model = LoadModel(ph, problem, hilum_position(cfg))
    level = model.forward_level()
    solver = make_solver(cfg, problem, model)
    sign = sign_check(solver, problem, cfg.fit.sign_check_q, ph.nu.value)
    solver.set_regions(level.labels, level.n_solver)
    X_ref, tris = problem.reference, problem.tris
    V0 = signed_volume(X_ref, tris)
    nu = ph.nu.value
    log.info("load model: %s; E %.0f Pa, nu %.3f, wall %s", describe_load(model, ph), ph.E_Pa.value, nu,
             "on" if problem.has_wall else "off")
    t0 = time.time()
    n_solves = [0, 0]                                           # done, failed

    def solve(q0, slope=None):
        """(surface displacement or None, volume ratio) at uniform p/E q0, warm-started; slope: another gravity
        slope than the config's (the continuation in E of the volume search)."""
        x = np.array([q0])
        body = level.body(x)
        q = level.q_solver(x)
        if slope is not None:                                   # the volume search's level: one region per free
            q = q0 + slope * model.hn[model.free]               # triangle (forward_level)
            body = slope if model.has_body else 0.0
        n_solves[0] += 1
        timeouts = solver.stats().get("fail_time", 0)
        Us = solver.solve(sign * q, nu, body) if model.has_body else solver.solve(sign * q, nu)
        if Us is None:
            n_solves[1] += 1
            st = solver.stats()
            log.info("  q0 %.4f%s: solve failed (solver so far: %s)", q0,
                     "" if slope is None else ", gravity slope %.3f" % slope, ", ".join(
                "%s %s" % (k, v) for k, v in st.items() if v and (k.startswith("fail") or k == "newton_calls")))
            if solver.stats().get("fail_time", 0) > timeouts:      # a smaller q0 will not be faster
                raise timeout_error(solver, q0)
            return None, None
        r = signed_volume(X_ref + Us, tris) / V0
        log.info("  q0 %.4f%s: volume %.1f %% of the inflated one", q0,
                 "" if slope is None else ", gravity slope %.3f" % slope, 100 * r)
        return Us, r

    search = None
    if ph.volume_ratio is None:
        q0 = ph.q0.value if ph.q0 is not None else ph.p0_Pa / ph.E_Pa.value
        Us, _ = solve(q0)
        if Us is None:
            raise RuntimeError("the forward solve failed (q0 %.3f): failed Newton runs by reason above (inverted = an "
                               "element inverted, beyond the compression barrier or out of the wall grid; maxit = "
                               "not converged); a smaller solver.min_load_step or more load_steps may get through" % q0)
    else:
        slope = model.slope_of_E(ph.E_Pa.value)
        try:
            q0, Us, search = find_q0(solve, ph.volume_ratio, nu, fc, slope)
        except FailedFromRest:
            if not slope > 0.0 or model.extent is None:
                raise
            if not np.allclose(level.q_solver(np.array([0.0])), slope * model.hn[model.free]):
                raise RuntimeError("continuation in E: the forward level is not one region per free triangle")
            q0, Us, search = find_q0_by_continuation(solve, ph.volume_ratio, nu, fc, slope)
    x = np.array([q0])
    q_tri = level.q_tri(x)
    physics = model.describe(level, x)
    physics["fitted"] = []                                      # nothing is fitted in a forward run
    state = dict(Us=Us, solver_state=solver.get_state(), q=level.q_solver(x), nu=nu, body=level.body(x),
                 body_direction=model.body_direction, sign=sign, tri_labels=level.labels.copy(), q_tri=q_tri,
                 params=x, physics=physics)
    write_run(cfg, problem, solver, state, "collapse", dict(
        solves=n_solves[0], failed_solves=n_solves[1], elapsed_min=(time.time() - t0) / 60, volume_search=search))
    if fc.sequence_frames > 0:
        make_sequence(cfg, fc.sequence_frames, solver=solver)
    return cfg.run_dir


FAILS_FROM_REST = 4                                             # failed solves before any converged one: stop
CONTINUATION_E = (4.0, 16.0)                                    # E x these for the first state of the continuation
CONTINUATION_FAILS = 6                                          # failed steps of the slope ramp: stop


class FailedFromRest(RuntimeError):
    """The volume search failed before any converged solve."""


def find_q0(solve, target, nu, fc, slope=0.0, q_start=None):
    """q0 with volume ratio `target` (tolerance fc.volume_tol): (q0, displacement, search record).
    First guess from the hydrostatic response, 1 - V/V0 = q / (K/E); then secant steps kept inside
    the bracket; a failed solve halves the step from the last good q0 (a solve out of time stops the
    run instead: see run). FAILS_FROM_REST failures before any converged solve stop the search (q0 is then
    1/16 of the first guess): what fails is the part of the load that does not scale with q0, the gravity
    gradient `slope` (s_g = rho g L / E), and halving q0 does not reduce it (patient_2 at E 118 Pa, slope 3.81,
    13 halvings down to q0 0.0002 in 1 h 47, 2026-12-12): run then tries find_q0_by_continuation.
    q_start: the first q0 (default the hydrostatic guess), for a search from a warm state."""
    K = 1.0 / (3.0 * (1.0 - 2.0 * nu))
    lo = (0.0, 1.0)                                             # (q0, ratio) with ratio > target
    hi = None                                                   # ... with ratio < target
    good = None                                                 # last converged (q0, Us, ratio)
    q = max((1.0 - target) * K, 1e-3) if q_start is None else float(q_start)
    history = []
    fails = 0
    for _ in range(fc.max_search_solves):
        Us, r = solve(q)
        if Us is None:
            fails += 1
            if good is None and fails >= FAILS_FROM_REST:
                raise FailedFromRest(
                    "volume search: the first %d solves failed, down to q0 %.4f: the load that does not scale with q0, "
                    "the gravity gradient (slope %.2f p/E = rho g L / E), is likely too large for this model: E too "
                    "low (a rule extrapolated beyond its patients?)" % (fails, q, slope))
            base = good[0] if good is not None else 0.0
            q = base + 0.5 * (q - base)
            if abs(q - base) < 1e-4:
                break
            continue
        history.append((float(q), float(r)))
        good = (q, Us, r)
        if abs(r - target) <= fc.volume_tol:
            log.info("volume ratio %.3f reached with q0 %.4f (%d solves)", r, q, len(history))
            return q, Us, dict(target=target, reached=float(r), q0=float(q), history=history)
        if r > target:
            lo = (q, r)
        else:
            hi = (q, r)
        if hi is None:                                          # not bracketed yet: extrapolate, at most x2
            # slope of the last two solves (the curve flattens near the compression limit, where the
            # secant from the origin gives ever smaller steps), else the secant from the origin
            prev = [h for h in history[:-1] if h[1] > target]
            slope = (lo[1] - 1.0) / lo[0] if lo[0] > 0 else -1.0 / K
            if prev and lo[0] != prev[-1][0]:
                local = (lo[1] - prev[-1][1]) / (lo[0] - prev[-1][0])
                slope = local if local < 0 else slope
            q = min(lo[0] + (target - lo[1]) / slope, 2.0 * lo[0] + 0.05) if slope < 0 else 2.0 * lo[0] + 0.05
        else:
            qs = lo[0] + (target - lo[1]) * (hi[0] - lo[0]) / (hi[1] - lo[1])
            w = hi[0] - lo[0]
            q = min(max(qs, lo[0] + 0.1 * w), hi[0] - 0.1 * w)   # keep away from the ends
    if good is None:
        raise RuntimeError("volume search: no forward solve converged")
    best = min(history, key=lambda h: abs(h[1] - target))
    raise RuntimeError("volume ratio %.3f not reached in %d solves (closest: %.3f at q0 %.4f); raise "
                       "collapse.max_search_solves or check the failed solves" % (target, fc.max_search_solves,
                                                                                 best[1], best[0]))


def find_q0_by_continuation(solve, target, nu, fc, slope):
    """The volume search when every solve from rest failed: continuation in E. solve(q0, slope) as in run.

    In p/E units the state depends on q0 and the gravity slope s_g = rho g L / E only, so a stiffer E is
    a smaller slope. The search is first run at slope / f (E x f, f in CONTINUATION_E) until one converges,
    then the slope is stepped up to the given one at that q0 (at most x2 a step, a failed step taken
    smaller, each solve warm-started from the last converged state), then the search is run again at the
    given slope from there. Same equilibrium as a solve from rest, when that converges (patient_2, fraction
    100x, E 125 Pa about its own fit's E, slope 3.60: four solves from rest failed, 2026-12-13; the fit had
    reached the same state from a stiffer start)."""
    first = None
    for f in CONTINUATION_E:
        log.info("volume search from rest failed: continuation in E, search at E x %g (gravity slope %.3f "
                 "instead of %.3f)", f, slope / f, slope)
        try:
            first = (f,) + find_q0(lambda q, s=slope / f: solve(q, s), target, nu, fc, slope / f)
            break
        except FailedFromRest:
            continue
    if first is None:
        raise FailedFromRest("volume search: the solves from rest failed at E x 1 and, continued in E, at E x %s: "
                             "the gravity gradient (slope %.2f p/E = rho g L / E) is likely too large for this "
                             "model: E too low (a rule extrapolated beyond its patients?)" % (
                                 " and x ".join("%g" % f for f in CONTINUATION_E), slope))
    f, q, _, rec0 = first
    s, step, fails, ramp = slope / f, 2.0, 0, []
    while s < slope:
        s_next = min(slope, s * step)
        Us, r = solve(q, s_next)
        if Us is None:
            fails += 1
            if fails >= CONTINUATION_FAILS:
                raise RuntimeError("volume search, continuation in E: the gravity slope stopped at %.3f of %.3f "
                                   "(q0 %.4f, %d failed steps)" % (s, slope, q, fails))
            step = np.sqrt(step)
            continue
        s = s_next
        ramp.append((float(s), float(r)))
    log.info("continuation in E: gravity slope %.3f reached at q0 %.4f (%d steps, %d failed); volume search "
             "from there", slope, q, len(ramp), fails)
    q, Us, rec = find_q0(lambda q: solve(q, slope), target, nu, fc, slope, q_start=q)
    rec["continuation"] = dict(E_factor=f, search=rec0, q0=float(rec0["q0"]), slope_ramp=ramp, failed_steps=fails)
    return q, Us, rec
