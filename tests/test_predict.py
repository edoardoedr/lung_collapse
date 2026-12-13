"""The prediction entry point (eurelaps_lung/predict.py) as the 3D Slicer extension uses it: imports
without the optional libraries, the packaged defaults, a run from a config dict.

    python tests/test_predict.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import stubs
import fakes  # noqa: F401
import test_wall_potential as W
from eurelaps_lung import predict
from eurelaps_lung.config import E_RULE_A, E_RULE_B, load_config

# Not on the prediction path: importing it must not need these (vtk is Slicer's, netgen runs in a
# subprocess, pyacvd is imported inside the remesh, torch only when the core is built).
OPTIONAL = ("torch", "warp", "getfem", "itk", "sklearn", "nvmath", "pypardiso", "gmsh", "pyvista", "pyacvd", "netgen")
PREDICTION_MODULES = ("eurelaps_lung.predict", "eurelaps_lung.surface_mesh", "eurelaps_lung.hilum",
                      "eurelaps_lung.fem.setup", "eurelaps_lung.fem.forward", "eurelaps_lung.fem.sequence",
                      "eurelaps_lung.fem.results", "eurelaps_lung.fem.solvers.nodal", "eurelaps_lung.calibration",
                      "eurelaps_lung.ct", "eurelaps_lung.fem.solvers.device")

IMPORT_CHECK = r"""
import importlib.abc, sys
from unittest.mock import MagicMock
BLOCK, MOCK = set(sys.argv[1].split(",")), ("vtk", "vtkmodules")
class F(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top in BLOCK:
            raise ImportError("blocked: " + name)
        if top in MOCK:
            import importlib.machinery as m
            class L(importlib.abc.Loader):
                def create_module(self, spec):
                    x = MagicMock(name=spec.name); x.__path__, x.__spec__, x.__name__ = [], spec, spec.name; return x
                def exec_module(self, module): pass
            return m.ModuleSpec(name, L(), is_package=True)
sys.meta_path.insert(0, F())
sys.path.insert(0, sys.argv[2])
import importlib
for mod in sys.argv[3].split(","):
    importlib.import_module(mod)
print("ok")
"""


def test_imports_without_optional_libraries():
    r = subprocess.run([sys.executable, "-c", IMPORT_CHECK, ",".join(OPTIONAL), str(stubs.ROOT),
                        ",".join(PREDICTION_MODULES)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]
    return "%d modules with %s blocked" % (len(PREDICTION_MODULES), ", ".join(OPTIONAL))


def filled(out, ct=True, **extra):
    """The defaults filled for karl04; ct: with the CT values the barrier needs (emphysema no, 180 kg/m3)."""
    cfg = predict.default_config()
    cfg.update(patient="karl04", data_dir=".", output_dir=str(out),
               inputs={"inflated": "lung.vtk", "collapsed": None, "structures": {}}, **extra)
    if ct:
        cfg["physics"].update(emphysema=False, ct_density=180.0)
    return cfg


def test_default_config():
    """The packaged defaults load from a dict and give the calibrated model."""
    cfg = load_config(filled("/tmp/x"), predict.collapse_overrides(40.0))
    ph = cfg.physics
    E = 10 ** (E_RULE_A + E_RULE_B * 40.0)
    assert abs(ph.E_Pa.value - E) < 1e-6 * E and abs(ph.volume_ratio - 0.6) < 1e-12
    assert ph.nu.value == 0.30 and ph.tissue_density == 200.0 and ph.gravity["names"] == ("supine", "supine")
    assert cfg.solver.core == "torch" and cfg.solver.options["device"] is None          # the standard: automatic
    assert cfg.solver.options["linear_solver"] is None and cfg.collapse.sequence_frames == 30
    assert cfg.hilum.lung == cfg.inflated and cfg.source is None and cfg.raw["patient"] == "karl04"
    b = ph.barrier
    assert b["source"] == "ct" and b["onset"] == 0.03 and abs(b["phi"] - 180.0 / 1050) < 1e-12
    return "E %.0f Pa at 40 %%, hilum on the inflated lung, barrier phi %.3f onset 0.03, torch, device and solver automatic" % (
        E, b["phi"])


def test_defaults_match_template():
    """configs/templates/new_patient.json (command line) = the packaged defaults, but the solver platform."""
    t = json.loads((stubs.ROOT / "configs/templates/new_patient.json").read_text())
    d = predict.default_config()
    strip = lambda x: json.loads(json.dumps(x), object_hook=lambda o: {k: v for k, v in o.items() if not k.startswith("_")})
    for k in ("geometry", "fem_setup", "physics"):
        assert strip(t[k]) == strip(d[k]), k
    assert strip(t["hilum"]) == strip(d["hilum"])
    same = {k: v for k, v in strip(d["solver"]).items() if k not in ("device", "linear_solver", "max_solve_s")}
    assert all(strip(t["solver"])[k] == v for k, v in same.items())
    return "geometry, hilum, fem_setup, physics equal"


def test_run_from_dict():
    """predict.run on a config dict: karl04's problem.npz already there, so only the forward runs."""
    p = W.problem()
    if p is None:
        return "skipped"
    out = Path(tempfile.mkdtemp(prefix="lung_predict_")) / "out"
    (out / "fem/setup").mkdir(parents=True)
    p.save(out / "fem/setup/problem.npz")
    cfg = filled(out)
    cfg["solver"] = {"core": "numpy_core:NumpySolver", "wall_update": "potential", "adaptive_steps": True,
                     "warm_substeps": True, "newton_maxit": 50, "load_steps": 4, "max_solve_s": 60}
    s = predict.run(cfg, collapse=20.0, frames=0, run_name="p20")
    assert abs(s["collapse_percent"] - 20.0) <= 100 * 0.006 and abs(s["physics"]["E_rule"]["collapse_percent"] - 20.0) < 1e-9
    assert (out / "logs/config_used_predict.json").is_file() and (out / "runs/p20/state.npz").is_file()
    return "collapse %.2f %% (asked 20), E %.0f Pa from the rule, %d solves" % (
        s["collapse_percent"], s["physics"]["E_Pa"], s["solves"])


def test_drive_by_pressure():
    """p0 instead of the collapse %: the E rule cannot apply (clear error), E given works; collapse and p0
    together are refused; estimate() matches the rules."""
    try:
        load_config(filled("/tmp/x"), predict.pressure_overrides(330.0, None))
        raise AssertionError("the E rule with p0 must fail")
    except ValueError as e:
        assert "give E as a number" in str(e), e
    ph = load_config(filled("/tmp/x"), predict.pressure_overrides(330.0, 1300.0) + predict.E_overrides(1300.0)).physics
    assert ph.p0_Pa == 330.0 and ph.E_Pa.value == 1300.0 and ph.volume_ratio is None and ph.E_rule is None
    for kw in (dict(collapse=40.0, p0=330.0),):
        try:
            predict.run(filled("/tmp/x"), **kw)
            raise AssertionError("collapse and p0 together must fail")
        except ValueError as e:
            assert "not both" in str(e)
    e = predict.estimate(collapse=40.0)
    assert abs(e["E_Pa"] - 10 ** (E_RULE_A + E_RULE_B * 40.0)) < 1e-6
    assert abs(predict.estimate(p0=e["p0_Pa"], E=e["E_Pa"])["collapse_percent"] - 40.0) < 1e-9
    assert predict.estimate(p0=1600.0)["E_Pa"] == predict.PRESSURE_E_PA == 1200.0   # p0 without E: E fixed
    return "p0 330 Pa, E 1300 Pa; at 40 %% the rules expect p0 %.0f Pa" % e["p0_Pa"]



def test_model_rules():
    """Each prediction model has its own packaged rule file, which says its model (MODEL_PRESETS): the estimate
    of a model uses its rule and its E with p0; a rule of another model is refused."""
    from eurelaps_lung import calibration
    out = []
    for model, p in predict.MODEL_PRESETS.items():
        r = calibration.load_rule(predict.model_rules_path(model))
        assert r["model"] == model and r["q0"]["n"] == r["n"], (model, r.get("model"))
        e = predict.estimate(collapse=40.0, model=model)
        assert abs(e["E_Pa"] - 10 ** (r["a"] + r["b"] * 40.0)) < 1e-6
        assert predict.estimate(p0=1600.0, model=model)["E_Pa"] == p["pressure_E_Pa"]
        out.append("%s %.0f Pa" % (model, e["E_Pa"]))
    fast = calibration.load_rule(predict.model_rules_path("fast"))
    assert predict.estimate(collapse=40.0, model="accurate") == predict.estimate(collapse=40.0, model="fraction")
    for model, path in (("fraction", predict.model_rules_path("fast")), ("fast", predict.model_rules_path("conforming"))):
        try:
            predict.estimate(collapse=40.0, model=model, params=path)
            raise AssertionError("rule of another model accepted for %s" % model)
        except ValueError as e:
            assert "of the model" in str(e)
    assert fast["a"] == E_RULE_A
    try:                                                     # the trees' rule needs the three trees
        predict.run(filled("/tmp/x"), collapse=40.0, model="fraction", structures={"veins": "/x/v.vtk"})
        raise AssertionError("model fraction without airways and arteries accepted")
    except ValueError as e:
        assert "airways, arteries" in str(e), e
    return "E at 40 %%: %s; other models' rules refused; the trees required" % ", ".join(out)


def test_emphysema_and_barrier():
    """The Slicer inputs: emphysema yes / no, CT density and emphysema volume, the barrier from them
    (always on: part of the calibrated model)."""
    from eurelaps_lung import ct
    base = predict.pressure_overrides(1600.0, 1200.0) + predict.E_overrides(1200.0)
    ph = load_config(filled("/tmp/x"), base + predict.ct_overrides(True, 180.0, 20.0, True)).physics
    assert ph.barrier["onset"] == 0.03                            # barrier=True keeps the calibrated barrier
    assert ph.emphysema is True and ph.ct_density == 180.0 and ph.ct_emphysema == 20.0
    assert abs(ph.barrier["phi"] - ct.barrier_phi(180.0, True, 20.0)) < 1e-12
    assert abs(ph.barrier["phi"] - (180 / 1050 + 0.54 * 0.20)) < 1e-12
    no = load_config(filled("/tmp/x"), base + predict.ct_overrides(False, 180.0, 20.0, True)).physics
    assert abs(no.barrier["phi"] - 180 / 1050) < 1e-12                  # emphysema no: the index is ignored
    try:
        load_config(filled("/tmp/x", ct=False), base + predict.ct_overrides(None, 180.0, 20.0))
        raise AssertionError("the barrier without physics.emphysema must fail")
    except ValueError:
        pass
    pend = load_config(filled("/tmp/x", ct=False), base + predict.ct_overrides(True))
    assert pend.physics.barrier["pending"]                        # waits for the `ct` step
    try:
        pend.solver_options()
        raise AssertionError("an unresolved barrier must not reach the solver")
    except ValueError as e:
        assert "inputs.ct" in str(e)
    from eurelaps_lung.config import resolve_barrier
    pend.physics.ct_density, pend.physics.ct_emphysema = 180.0, 20.0
    assert abs(resolve_barrier(pend.physics)["phi"] - ph.barrier["phi"]) < 1e-12
    try:
        predict.ct_overrides(True, 180.0, 20.0, False)
        raise AssertionError("barrier=False must be refused")
    except ValueError as e:
        assert "calibrated model" in str(e)
    # no CT values and no inputs.ct: refused by run() before the geometry is built
    try:
        predict.run(filled("/tmp/x", ct=False), collapse=40.0, emphysema=True)
        raise AssertionError("a prediction without the CT values must fail")
    except ValueError as e:
        assert "inputs.ct" in str(e) and "ct_density" in str(e) and "ct_emphysema" in str(e), e
    assert predict.ct_missing(load_config(filled("/tmp/x"), base)) is None
    return "phi %.3f with emphysema, %.3f without; missing inputs and barrier off refused" % (
        ph.barrier["phi"], no.barrier["phi"])


def test_run_driven_by_pressure():
    """predict.run(p0=, E=) on karl04's problem.npz: the collapse % is the result; summary.prediction."""
    p = W.problem()
    if p is None:
        return "skipped"
    out = Path(tempfile.mkdtemp(prefix="lung_predict_")) / "out"
    (out / "fem/setup").mkdir(parents=True)
    p.save(out / "fem/setup/problem.npz")
    cfg = filled(out)
    cfg["solver"] = {"core": "numpy_core:NumpySolver", "wall_update": "potential", "adaptive_steps": True,
                     "warm_substeps": True, "newton_maxit": 50, "load_steps": 4, "max_solve_s": 60}
    s = predict.run(cfg, p0=300.0, E=1300.0, frames=0, run_name="p0")
    s2 = predict.run(cfg, p0=300.0, frames=0, run_name="p0_Efixed")              # E not given: 1200 Pa
    assert s2["physics"]["E_Pa"] == predict.PRESSURE_E_PA
    pr = s["prediction"]
    assert pr["driven_by"] == "p0" and pr["p0_asked"] == 300.0 and s["physics"]["E_Pa"] == 1300.0
    assert abs(s["physics"]["p0_Pa"] - 300.0) < 1e-6 and pr["estimate"]["from"] == "p0"
    return "collapse %.1f %% (estimate %.1f %%)" % (s["collapse_percent"], pr["estimate"]["collapse_percent"])


if __name__ == "__main__":
    stubs.run_tests(globals())
