"""Calibration rules (eurelaps_lung/calibration.py) and the parameters main_predict.py puts in a
config: numpy only, no problem.npz needed.

    python tests/test_calibration.py
"""

import json
import math
import tempfile
from pathlib import Path

import stubs
from eurelaps_lung import predict as main_predict
from eurelaps_lung import calibration as C
from eurelaps_lung.config import load_config


def synthetic(a=3.6, b=-0.0135, rho=200.0, n=8, c=None):
    """Fit summaries that follow log10 E = a + b * collapse % exactly (with c: log10 s_g law)."""
    out, dens = {}, {}
    for i in range(n):
        pct, L, rm = 20.0 + 8.0 * i, 180.0 + 5.0 * i, 80.0 + 7.0 * i
        if c is None:
            E = 10 ** (a + b * pct)
        else:
            E = rho * C.G / 1000 * L / 10 ** (a + b * pct + c * math.log10(rm))
        out["p%d" % i] = {"target_volume_ratio": 1 - pct / 100, "assd_mm": 3.0,
                          "physics": {"E_Pa": E, "nu": 0.3, "q0": 10 ** (-0.9 + 0.01 * pct), "tissue_density_kg_m3": rho,
                                      "gravity": {"extent_mm": L, "slope_pE": C.slope_of(E, rho, L)}}}
        dens["p%d" % i] = rm
    return out, dens


def test_rule_E():
    s, _ = synthetic()
    r = C.fit_rule(s, "E")
    assert abs(r["a"] - 3.6) < 1e-9 and abs(r["b"] + 0.0135) < 1e-11 and r["residual_sd"] < 1e-9
    E, rho = C.apply_rule(r, 50.0)
    assert abs(E - 10 ** (3.6 - 0.0135 * 50)) < 1e-6 and rho == 200.0 and r["nu"] == 0.3
    s250, _ = synthetic(rho=250.0)                              # fits at 250: E rescaled to 200, same slope
    r250 = C.fit_rule(s250, "E")
    assert abs(r250["a"] - (3.6 + math.log10(0.8))) < 1e-9 and r250["tissue_density"] == 200.0
    return "a %.4f, b %.5f; E at 50 %% %.0f Pa" % (r["a"], r["b"], E)


def test_rule_E_rho_and_sg_rho():
    s, dens = synthetic()
    r = C.fit_rule(s, "E_rho", dens)
    E, rho = C.apply_rule(r, 30.0, rho_meas=100.0)
    assert rho == 100.0 and E > 0
    s, dens = synthetic(a=-0.5, b=0.004, c=0.3)
    r = C.fit_rule(s, "sg_rho", dens)
    assert abs(r["c"] - 0.3) < 1e-9 and abs(r["a"] + 0.5) < 1e-9
    p = s["p3"]
    E, rho = C.apply_rule(r, C.collapse_pct(p), dens["p3"], C.extent(p))
    assert abs(E - p["physics"]["E_Pa"]) < 1e-6 * E and rho == 200.0
    return "sg_rho recovers c %.3f and the patients' E" % r["c"]


def test_in_bounds():
    s, _ = synthetic()
    s["p0"]["physics"]["E_Pa"] = 15500.0
    s["p1"]["physics"]["E_Pa"] = 170.0
    ok = [p for p in s if C.in_bounds(s[p])]
    assert "p0" not in ok and "p1" not in ok and len(ok) == len(s) - 2
    old, _ = synthetic(rho=250.0)                               # fits at 250 with the old bounds 200-20000
    old["p0"]["physics"]["E_Pa"] = 19500.0                      # at the bound: 15600 at 200
    old["p1"]["physics"]["E_Pa"] = 1500.0                       # 1200 at 200: inside
    assert not C.in_bounds(old["p0"]) and C.in_bounds(old["p1"])


def test_fit_overrides():
    cfg = config()
    sets = C.fit_overrides(cfg, ["physics.E_Pa", "nu"])
    cfg2 = load_config(cfg.source, sets)
    ph = cfg2.physics
    assert ph.E_Pa.fit and ph.nu.fit and ph.q0.fit and ph.E_Pa.bounds == (160.0, 16000.0)
    assert ph.E_Pa.value == 1360.0 and ph.q0.value == 0.3
    return " ".join(sets)


def config(**physics):
    d = Path(tempfile.mkdtemp(prefix="lung_calib_"))
    raw = {"patient": "x", "data_dir": ".", "output_dir": "out", "inputs": {"inflated": "lung.vtk"},
           "physics": {"E_Pa": 1360.0, "materials": {"parenchyma": {"nu": 0.3}}, "ct_density": 90.0, **physics}}
    (d / "cfg.json").write_text(json.dumps(raw))
    return load_config(d / "cfg.json")


def test_predict_overrides():
    """main_predict: the rule file and --collapse give a config with E from the rule, volume_ratio."""
    s, _ = synthetic()
    r = C.fit_rule(s, "E")
    cfg = config()
    sets = C.rule_overrides(r, 40.0, cfg.physics.ct_density) + main_predict.collapse_overrides(40.0)
    ph = load_config(cfg.source, sets).physics
    assert abs(ph.volume_ratio - 0.6) < 1e-12 and ph.tissue_density == 200.0 and ph.nu.value == 0.3
    assert abs(ph.E_Pa.value - C.apply_rule(r, 40.0)[0]) < 1e-6 and ph.E_rule["a"] == r["a"]
    fit = {"physics": {"E_Pa": 800.0, "nu": 0.35, "q0": 0.42, "tissue_density_kg_m3": 200.0}}
    ph = load_config(cfg.source, main_predict.fit_run_overrides(fit, with_q0=True)).physics
    assert ph.E_Pa.value == 800.0 and ph.nu.value == 0.35 and ph.q0.value == 0.42 and ph.tissue_density == 200.0
    return "E %.0f Pa at 40 %%" % ph.E_Pa.value


def test_rule_on_local_fits():
    """The rule of the 12 fitE_nu30 fits (gmsh meshes, density 250) = the built-in one at 200 until 2026-11-18
    (3.5332, -0.013455; the built-in rule is now the Netgen one, fitted on the server)."""
    root = Path(stubs.ROOT) / "results"
    s = {f.parts[-4]: json.loads(f.read_text()) for f in root.glob("*/runs/fitE_nu30/summary.json")}
    if not s:
        return "skipped"
    r = C.fit_rule({p: v for p, v in s.items() if C.in_bounds(v)}, "E")
    assert r["n"] == 12 and abs(r["a"] - 3.5332) < 1e-4 and abs(r["b"] + 0.013455) < 1e-6
    return "a %.4f, b %.6f, %d patients" % (r["a"], r["b"], r["n"])


def test_q0_rule_and_estimate():
    """The rule file has the q0 rule (same patients); estimate() goes collapse % -> E, p0 and back."""
    s, _ = synthetic()
    r = C.fit_rule(s, "E")
    q = r["q0"]
    assert abs(q["a"] + 0.9) < 1e-9 and abs(q["b"] - 0.01) < 1e-11 and q["n"] == 8 and q["residual_sd"] < 1e-9
    e = C.estimate(r, collapse_percent=40.0)
    assert abs(e["E_Pa"] - C.apply_rule(r, 40.0)[0]) < 1e-9 and abs(e["q0"] - 10 ** (-0.9 + 0.4)) < 1e-12
    assert abs(e["p0_Pa"] - e["q0"] * e["E_Pa"]) < 1e-9 and e["in_range"] and e["from"] == "collapse"
    back = C.estimate(r, p0=e["p0_Pa"], E=e["E_Pa"])
    assert abs(back["collapse_percent"] - 40.0) < 1e-9 and back["from"] == "p0"
    for bad in (dict(), dict(collapse_percent=40.0, p0=300.0), dict(p0=300.0)):
        try:
            C.estimate(r, **bad)
            raise AssertionError("no error for %s" % bad)
        except ValueError:
            pass
    return "q0 rule a %.3f b %.4f; 40 %% -> p0 %.0f Pa -> %.1f %%" % (q["a"], q["b"], e["p0_Pa"], back["collapse_percent"])


def test_rules_file():
    """The default rules are a file (eurelaps_lung/data/rules.json) = config.E_RULE_*; $EURELAPS_RULES
    replaces it for {"rule": "collapse"} without touching the code."""
    import os
    from eurelaps_lung import config as K
    d = C.load_rules()
    assert d["rule"] == "E" and (d["a"], d["b"]) == (K.E_RULE_A, K.E_RULE_B) and d["q0"]["n"] == d["n"]
    assert K.E_RULE_INFO["collapse_percent_range"] == tuple(d["collapse_range"])
    s, _ = synthetic(a=3.0, b=-0.01)
    path = Path(tempfile.mkdtemp()) / "rules.json"
    path.write_text(json.dumps(C.fit_rule(s, "E")))
    raw = json.loads(config().source.read_text())
    raw["physics"]["E_Pa"] = {"rule": "collapse"}
    raw["physics"]["collapse"] = {"volume_ratio": 0.6}
    f = Path(tempfile.mkdtemp()) / "cfg.json"
    f.write_text(json.dumps(raw))
    os.environ[C.RULES_ENV] = str(path)
    try:
        E = load_config(f).physics.E_Pa.value
        assert C.load_rules()["source"] == str(path)
    finally:
        del os.environ[C.RULES_ENV]
    assert abs(E - 10 ** (3.0 - 0.01 * 40)) < 1e-6
    assert abs(load_config(f).physics.E_Pa.value - 10 ** (K.E_RULE_A + K.E_RULE_B * 40)) < 1e-6
    return "default %s; $EURELAPS_RULES: E %.0f Pa at 40 %%" % (Path(d["source"]).name, E)


if __name__ == "__main__":
    stubs.run_tests(globals())
