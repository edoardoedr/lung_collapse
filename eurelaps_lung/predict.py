"""Prediction: the inflated lung of one patient (with airways / vessels for the hilum) collapsed by a
forward run with all the physics given. No collapsed lung is needed; with one in the config, the
errors against it are reported. The entry point of main_predict.py and of the 3D Slicer extension.

    python -m eurelaps_lung.predict --config work/config.json --collapse 40 [--frames 30]
    python -m eurelaps_lung.predict --config work/config.json --collapse target      # validation
    python -m eurelaps_lung.predict --config work/config.json --p0 330 --E 1300      # pressure given
    python -m eurelaps_lung.predict --config work/config.json --p0 1600 --E 1200 \
        --emphysema yes --ct-density 180 --ct-emphysema 20                          # surgery, 12 mmHg, no inputs.ct
    python -m eurelaps_lung.predict --estimate --collapse 40       # what the rules expect (no run, no config)
    python -m eurelaps_lung.predict --estimate --p0 330 --E 1300

Python:
    from eurelaps_lung import predict
    cfg = predict.default_config()            # the prediction defaults (eurelaps_lung/data/predict_default.json)
    cfg.update(patient="p1", data_dir="/work/p1", output_dir="/work/p1/out",
               inputs={"inflated": "lung.vtk", "collapsed": None, "ct": "ct.nii.gz",
                       "structures": {"airways": "airways.vtk", "arteries": "arteries.vtk", "veins": "veins.vtk"}})
    summary = predict.run(cfg, collapse=40, emphysema=False, frames=30)   # collapse % given: E from the rule
    summary = predict.run(cfg, p0=330, E=1300, emphysema=True)           # pressure given: the collapse % is the result
    summary = predict.run(cfg, p0=1600, E=1200, emphysema=True, ct_density=180, ct_emphysema=20)   # CT values given
    predict.estimate(collapse=40)    # {collapse_percent, E_Pa, p0_Pa, q0, ...}: the rules' expectation
    predict.estimate(p0=330, E=1300)
    predict.rules()                  # the rules in use (eurelaps_lung/data/rules.json or $EURELAPS_RULES)
    cfg, how = predict.configure(cfg, collapse=40, emphysema=False)  # run() without the collapse step: the config
    ...                                                              # with the whole physics, for another forward
    summary = predict.finish(cfg, how)                               # model (eurelaps_gnn's surrogate); then finish

Parameters (later ones win):
  params FILE      rule file of main_calibrate.py: E (and tissue_density, nu) from the collapse %
                   (and the CT density physics.ct_density for the rules E_rho / sg_rho)
  from_fit RUN     E, nu, tissue_density of this patient's fit run output_dir/runs/RUN (and its q0
                   when collapse is not given: the fit reproduced)
  collapse P       collapse %: q0 is searched so that V_collapsed / V_inflated = 1 - P / 100;
                   "target" = the collapse % of the collapsed lung given in inputs.collapsed;
                   None = the config's physics.collapse (q0, p0_Pa or volume_ratio)
  p0 P [Pa]        the released pressure instead of the collapse % (q0 = p0 / E): the collapse % is the
                   result. The E rule needs the collapse %, so with p0 E is fixed: PRESSURE_E_PA = 1200 Pa
                   unless given (analysis/results.md 7i: at 12 mmHg the compression limit sets the volume)
  E [Pa]           E given (instead of the config's physics.E_Pa, or of 1200 Pa with p0)
  emphysema        True / False: does the CT show emphysema (the user's reading; physics.emphysema)
  ct_density       [kg/m3] density of the inflated lung on the CT (physics.ct_density; eurelaps_lung.ct.inflated_lung)
  ct_emphysema     [%] its emphysema volume, LAA%-950 (physics.ct_emphysema; the same function)
  barrier          the compression limit J >= phi, phi = ct_density / 1050 [+ 0.54 ct_emphysema / 100 if
                   emphysema] (physics.barrier {"phi": "ct", "onset": 0.03}; METHODOLOGY.md 3.4.1) is part of
                   the calibrated model (since 0.3.0: the rules were fitted with it), so it is always on: a
                   prediction needs emphysema (yes / no) and the CT values, from inputs.ct (the `ct` step) or
                   given (ct_density, and ct_emphysema when emphysema is yes). True is accepted (no change);
                   False is refused (research only: overrides ["physics.barrier=null"], not the calibrated model)
  overrides        ["section.key=value", ...], any config key
Without params / from_fit, E is the config's physics.E_Pa: in the defaults the rule {"rule": "collapse"}
of the rule file in use (eurelaps_lung/data/rules.json, or $EURELAPS_RULES).

summary.json gets "prediction": how the run was driven (collapse % or p0), what was asked, and the rules'
estimate for it (estimate()), to compare with what the run reached.

The model geometry (geometry -> hilum -> fem_setup) is built first when output_dir/fem/setup/problem.npz
is missing, or when `steps` asks for it (model accurate: fem/setup_<representation>_<structures>/
(config.setup_name), only fem_setup when the fast model's geometry is there, and again when its structures, their
files or fem_setup.structures change); the `ct` step (density and emphysema volume, eurelaps_lung/ct.py)
runs first when inputs.ct is given and output_dir/ct/ct_values.json is missing. Output: output_dir/runs/<run>/ (surface.vtp, state.npz,
summary.json) and, with frames > 0, the collapse sequence (runs/<run>/sequence/).
"""

import argparse
import copy
import json
import logging
import sys
from pathlib import Path
from importlib import resources

from . import calibration
from .config import load_config
from .runner import run_steps, start

log = logging.getLogger("eurelaps_lung")
GEOMETRY_STEPS = ("ct", "geometry", "hilum", "fem_setup")
# E [Pa] of a collapse driven by the pressure p0 when E is not given (user, 2026-12-03): at 12 mmHg the
# lung goes to the compression limit, the collapse % hardly depends on E (<= 5 points over 0.7-2 kPa),
# the shape by 2-8 mm (analysis/results.md 7i); the E rule needs the collapse %, unknown here.
PRESSURE_E_PA = 1200.0
DEFAULT_CONFIG = "predict_default.json"


def default_config():
    """The prediction defaults as a dict (a fresh copy): the model and solver settings of the calibrated
    model. The caller sets patient, data_dir, output_dir and inputs."""
    text = resources.files("eurelaps_lung").joinpath("data", DEFAULT_CONFIG).read_text()
    return copy.deepcopy(json.loads(text))


def collapse_overrides(collapse_percent):
    if collapse_percent is None:
        return []
    if not 0.0 <= collapse_percent < 100.0:
        raise ValueError("collapse: a percentage in [0, 100)")
    return ['physics.collapse={"volume_ratio": %.6f}' % (1.0 - collapse_percent / 100.0)]


def fit_run_overrides(summary, with_q0):
    """Overrides with the physics of a fit run's summary.json."""
    ph = summary["physics"]
    out = ["physics.E_Pa=%.6g" % ph["E_Pa"], "physics.materials.parenchyma.nu=%.6g" % ph["nu"],
           "physics.tissue_density=%.6g" % ph.get("tissue_density_kg_m3", 250.0)]
    if with_q0:
        out.append('physics.collapse={"q0": %.8g}' % ph["q0"])
    return out


def rules(path=None):
    """The rules in use (a rule file of main_calibrate.py): the packaged eurelaps_lung/data/rules.json, or
    $EURELAPS_RULES, or `path`. Keys: rule, a, b, n, residual_sd, collapse_range, q0 {a, b, ...}, source."""
    return calibration.load_rules(path)


def estimate(collapse=None, p0=None, E=None, params=None, model=None):
    """The rules' expectation before a run: collapse % [, E] -> E, q0, p0; or p0 and E -> q0, collapse %.
    params: a rule file instead of the model's (default: the model's, MODEL_PRESETS). See calibration.estimate.
    p0 without E: the model's pressure_E_Pa (fast: PRESSURE_E_PA)."""
    model = model_name(model)
    if p0 is not None and E is None:
        E = MODEL_PRESETS[model]["pressure_E_Pa"]
    r = rules(params if params is not None else model_rules_path(model))
    check_rule_model(r, model)
    return calibration.estimate(r, collapse_percent=collapse, p0=p0, E=E)


def pressure_overrides(p0, E):
    """--set items of a run driven by the pressure: physics.collapse p0_Pa (and E when given)."""
    if p0 is None:
        return []
    if not p0 > 0:
        raise ValueError("p0: a pressure > 0 Pa")
    out = ['physics.collapse={"p0_Pa": %.6g}' % float(p0)]
    return out


def E_overrides(E):
    if E is None:
        return []
    if not E > 0:
        raise ValueError("E: a Young's modulus > 0 Pa")
    return ["physics.E_Pa=%.6g" % float(E)]


def ct_overrides(emphysema=None, ct_density=None, ct_emphysema=None, barrier=None):
    """--set items for the CT values, the emphysema yes / no and the compression barrier."""
    out = []
    if emphysema is not None:
        out.append("physics.emphysema=%s" % ("true" if emphysema else "false"))
    if ct_density is not None:
        if not ct_density > 0:
            raise ValueError("ct_density: kg/m3 > 0")
        out.append("physics.ct_density=%.6g" % float(ct_density))
    if ct_emphysema is not None:
        if not 0.0 <= ct_emphysema <= 100.0:
            raise ValueError("ct_emphysema: LAA%-950 in [0, 100] %")
        out.append("physics.ct_emphysema=%.6g" % float(ct_emphysema))
    if barrier is False:
        raise ValueError("the compression barrier is part of the calibrated model (its rules were fitted with it): "
                         "it cannot be switched off in a prediction (research only: overrides physics.barrier=null)")
    return out


def ct_missing(cfg):
    """What a prediction still needs for its compression barrier (None: nothing): the CT values come from
    inputs.ct (the `ct` step, output_dir/ct/ct_values.json) or are given."""
    b = cfg.physics.barrier
    if b is None or not b.get("pending"):
        return None
    if cfg.ct is not None:
        return None                                             # the `ct` step measures them
    ph = cfg.physics
    need = (["ct_density"] if ph.ct_density is None else []) + (
        ["ct_emphysema (LAA%-950)"] if ph.emphysema and ph.ct_emphysema is None else [])
    return ("the prediction needs the CT values for the compression barrier (part of the calibrated model): "
            "give inputs.ct (the CT of the inflated lung: the `ct` step measures them), or %s" % " and ".join(need))


def lung_extent(cfg):
    """The lung's extent along gravity [mm] (rule sg_rho), from problem.npz."""
    from .fem.fit import hilum_position
    from .fem.load import LoadModel
    from .fem.problem import CollapseProblem
    model = LoadModel(cfg.physics, CollapseProblem.load(cfg.setup_dir / "problem.npz"), hilum_position(cfg))
    if model.extent is None:
        raise ValueError("the rule sg_rho needs gravity (physics.gravity)")
    return model.extent


def target_collapse_percent(cfg):
    """Collapse % of the collapsed lung of the config (its fem_setup target) against the inflated one."""
    from .fem.geometry import signed_volume
    from .fem.problem import CollapseProblem
    problem = CollapseProblem.load(cfg.setup_dir / "problem.npz")
    if not problem.has_target:
        raise ValueError("collapse 'target' needs the collapsed lung: inputs.collapsed, and fem_setup run with it "
                         "(steps geometry hilum fem_setup)")
    ratio = signed_volume(*problem.target_surface) / signed_volume(problem.reference, problem.tris)
    return 100.0 * (1.0 - ratio)


# The prediction models (user, 2026-12-13; NEXT.md, analysis/results.md 7o): each with its own mesh, its own rule
# file and its own E for a run driven by the pressure; a run uses the rule of its model, never another model's.
#   fast        the lung alone, the structures passive (tracked); the defaults' 10 mm mesh; data/rules.json
#   fraction    airways, arteries, veins as a volume fraction at 100x the parenchyma's E (METHODOLOGY.md 3.4.2) on
#               the 3.5 mm mesh: the model with the trees; data/rules_fraction.json (leave-one-out 6.52 mm against
#               7.17 without the trees, results 7o F3)
#   conforming  the same trees as tetrahedra of their own (100x, nu 0.45), the mesh refined around them: the
#               reference the fraction was validated against (research; slower); data/rules_conforming.json
# pressure_E_Pa: E of a run driven by p0 without E. fast: PRESSURE_E_PA (results 7i); the models with the trees:
# their rule's E at the collapse % where the fast rule gives PRESSURE_E_PA (33 %), the same place in their own
# cohort (user, 2026-12-13).
TREES = ("airways", "arteries", "veins")
MODEL_PRESETS = {
    "fast": dict(rules="rules.json", mesh_size_mm=None, representation=None, tree_material=None,
                 pressure_E_Pa=PRESSURE_E_PA),
    "fraction": dict(rules="rules_fraction.json", mesh_size_mm=3.5, representation="fraction",
                     tree_material={"name": "neo_hookean", "E_ratio": 100.0, "nu": 0.3}, pressure_E_Pa=650.0),
    "conforming": dict(rules="rules_conforming.json", mesh_size_mm=3.5, representation="conforming",
                       tree_material={"name": "neo_hookean", "E_ratio": 100.0, "nu": 0.45}, pressure_E_Pa=750.0),
}
MODEL_ALIASES = {"accurate": "fraction"}         # the name before 2026-12-13 (then the conforming placeholders)


def model_name(model=None):
    """The preset of `model` (None = fast; "accurate" = fraction, with a warning)."""
    if model is None:
        return "fast"
    if model in MODEL_ALIASES:
        log.warning("model %r is now called %r", model, MODEL_ALIASES[model])
        model = MODEL_ALIASES[model]
    if model not in MODEL_PRESETS:
        raise ValueError("model: %s" % " | ".join(MODEL_PRESETS))
    return model


def model_rules_path(model):
    """The packaged rule file of a prediction model (fast: $EURELAPS_RULES when set, as before)."""
    model = model_name(model)
    if model == "fast":
        return calibration.default_rules_path()
    return Path(str(resources.files("eurelaps_lung").joinpath("data", MODEL_PRESETS[model]["rules"])))


def check_rule_model(rule, model):
    """A rule file of another model is refused; one that does not say its model is accepted, with a warning for
    the models with the trees (their E is about half of the lung alone's)."""
    have = rule.get("model")
    if have is not None and have != model:
        raise ValueError("the rule file %s is of the model %r, the run is %r: give a rule of this model (default: "
                         "eurelaps_lung/data/%s)" % (rule.get("source"), have, model, MODEL_PRESETS[model]["rules"]))
    if have is None and model != "fast":
        log.warning("the rule file %s does not say its model: make sure it was fitted with the model %r",
                    rule.get("source"), model)


def structure_overrides(structures=None, model=None, materials=None):
    """Config overrides of the structures {name: surface file} and of the prediction model (MODEL_PRESETS).
    fast (default): all passive (tracked only). fraction / conforming: the three trees (here or in the config's
    inputs; run checks that all three are there: the rule was fitted with them) get the preset's material unless
    materials[name] says otherwise; the tumour stays passive unless materials gives it one; the representation
    and the mesh size of the preset (written into the config by a caller that builds it, e.g. the Slicer
    extension, so that every process that loads it sees the model)."""
    from .config import STRUCTURES
    model = model_name(model)
    preset = MODEL_PRESETS[model]
    structures = {k: v for k, v in (structures or {}).items() if v}
    bad = sorted(set(structures) - set(STRUCTURES)) + sorted(set(materials or {}) - set(STRUCTURES))
    if bad:
        raise ValueError("unknown structure(s) %s (%s)" % (", ".join(bad), ", ".join(STRUCTURES)))
    if model == "fast" and materials:
        raise ValueError("materials of the structures need a model with them (fraction or conforming), not fast")
    out = ["inputs.%s=%s" % (name, Path(f).resolve()) for name, f in structures.items()]
    for name in STRUCTURES:                          # the trees from the arguments or from the config's inputs
        m = (materials or {}).get(name, preset["tree_material"] if name in TREES else None)
        if m is not None:
            out.append("physics.materials.%s=%s" % (name, json.dumps(m)))
    if preset["representation"]:
        out += ["fem_setup.structures.representation=%s" % preset["representation"],
                "fem_setup.mesh_size_mm=%g" % preset["mesh_size_mm"]]
    return out


def mesh_mismatch(cfg):
    """Why the existing setup's mesh was made at another size than cfg's (None when the same, or not recorded):
    the fast model (10 mm) and the fraction model (3.5 mm) share output_dir/fem/setup."""
    f = cfg.setup_dir / "setup_summary.json"
    if not f.is_file():
        return None
    have = json.loads(f.read_text()).get("mesh_size_mm")
    if have is None or abs(float(have) - float(cfg.fem_setup.mesh_size_mm)) < 1e-9:
        return None
    return "mesh %g mm, the model needs %g mm" % (have, cfg.fem_setup.mesh_size_mm)


def run(config, collapse=None, params=None, from_fit=None, frames=None, run_name="predict", steps=None,
        overrides=(), base_dir=None, log_name="predict", p0=None, E=None, emphysema=None, ct_density=None,
        ct_emphysema=None, barrier=None, tumour=None, structures=None, model=None, materials=None):
    """Prediction of one patient; returns the run's summary (dict). The arguments are those of configure (the
    whole physics of the prediction); then the FEM collapse step and summary.json's "prediction" record."""
    cfg, how = configure(config, collapse=collapse, params=params, from_fit=from_fit, frames=frames,
                         run_name=run_name, steps=steps, overrides=overrides, base_dir=base_dir, log_name=log_name,
                         p0=p0, E=E, emphysema=emphysema, ct_density=ct_density, ct_emphysema=ct_emphysema,
                         barrier=barrier, tumour=tumour, structures=structures, model=model, materials=materials)
    run_steps(cfg, ["collapse"])
    return finish(cfg, how)


def finish(cfg, how):
    """summary.json of the run gets "prediction" (prediction_record); returns the summary."""
    path = cfg.run_dir / "summary.json"
    summary = json.loads(path.read_text())
    summary["prediction"] = prediction_record(summary, how["collapse"], how["p0"], how["E"], how["params"],
                                              how["model"])
    path.write_text(json.dumps(summary, indent=2))
    return summary


def configure(config, collapse=None, params=None, from_fit=None, frames=None, run_name="predict", steps=None,
              overrides=(), base_dir=None, log_name="predict", p0=None, E=None, emphysema=None, ct_density=None,
              ct_emphysema=None, barrier=None, tumour=None, structures=None, model=None, materials=None):
    """Everything of a prediction before the collapse step: the config with the whole physics (E from the rule
    or given, the collapse as volume_ratio / p0_Pa / q0, the CT values), the logging (runner.start), the model
    geometry built when missing. Returns (cfg, how): how = {collapse, p0, E, params, model}, what finish()
    records. Another forward model (the GNN surrogate, eurelaps_gnn) runs on the same cfg instead of the FEM.

    config: path of a JSON config, or a dict (e.g. default_config() filled in; relative data_dir /
    output_dir are then taken from base_dir, default the current folder). collapse (a % or "target") or
    p0 [Pa]: how the collapse is driven; E [Pa]: E given instead of the config's (with p0 and no E:
    PRESSURE_E_PA). emphysema (True / False, the user's reading of the CT: required), ct_density,
    ct_emphysema (from inputs.ct when not given): the compression barrier, always on (barrier=False is
    refused); see the module docstring. structures = {"tumour" | "airways" | "arteries" | "veins": closed
    surface file} inside the lung (tumour= is the same as structures={"tumour": ...}), carried through the
    collapse (fem/structures.py). model (MODEL_PRESETS): "fast" (default): they are passive,
    the lung alone as validated; "fraction": the three trees stiffen the lung (as a volume fraction, 3.5 mm mesh);
    "conforming": the same as tetrahedra of their own (research). Each model takes its own rule file (params:
    another one, which must be of the same model) and its own E with p0. materials = {structure: {"E_Pa" or
    "E_ratio", "nu"[, "name"]} or "parenchyma"} instead of the preset's."""
    if params is not None and from_fit is not None:
        raise ValueError("give params or from_fit, not both")
    if p0 is not None and collapse is not None:
        raise ValueError("give the collapse % or the pressure p0, not both: with p0 the collapse % is the result")
    model = model_name(model)
    preset = MODEL_PRESETS[model]
    E_fixed = p0 is not None and E is None
    if E_fixed:
        E = preset["pressure_E_Pa"]                             # pressure-driven: E fixed (results 7i)
    base =["run_name=%s" % run_name] + (["collapse.sequence_frames=%d" % frames] if frames is not None else [])
    target = isinstance(collapse, str)
    if target and collapse != "target":
        raise ValueError("collapse: a percentage, 'target' or None")
    coll = [] if target else collapse_overrides(collapse)
    structures = dict(structures or {}, **({"tumour": tumour} if tumour else {}))
    overrides = (structure_overrides(structures, model, materials) + list(overrides)   # the caller's win
                 + pressure_overrides(p0, E) + E_overrides(E)
                 + ct_overrides(emphysema, ct_density, ct_emphysema, barrier))
    cfg = load_config(config, base + coll + overrides, base_dir=base_dir)
    missing = ct_missing(cfg)
    if missing:
        raise ValueError(missing)                               # before minutes of geometry
    if model != "fast":
        trees = [t for t in TREES if t not in cfg.inside]
        if trees:
            raise ValueError("model %s was calibrated with airways, arteries and veins: give %s (or use the model "
                             "fast)" % (model, ", ".join(trees)))
    start(cfg, log_name, overrides)
    if E_fixed:
        log.info("collapse driven by the pressure p0 %.0f Pa: E %.0f Pa (fixed in this mode: the final volume is "
                 "set by the compression limit, E moves the shape by a few mm)", p0, E)
    if cfg.physics.barrier is None:
        log.warning("no compression barrier (physics.barrier null): not the calibrated model, the rules were "
                    "fitted with it")

    if target and cfg.collapsed is None:
        raise ValueError("collapse 'target' needs inputs.collapsed (the collapsed lung)")
    have = (cfg.setup_dir / "problem.npz").is_file()
    if not steps and have:
        from .fem.structures import setup_mismatch
        why = setup_mismatch(cfg) or mesh_mismatch(cfg)         # a mesh made for other structures, or size
        if why:
            log.info("the setup %s was made for other structures (%s): rebuilt", cfg.setup_dir, why)
            steps = ["fem_setup"]
    if not steps and not have and cfg.model == "accurate" and (cfg.output_dir / "fem" / "setup" / "problem.npz").is_file() \
            and cfg.fem_setup.reference.is_file() and cfg.fem_setup.anchor.is_file():
        steps = ["fem_setup"]                                   # the fast model's geometry and hilum are there
    steps = list(steps) if steps else ([] if have else [s for s in GEOMETRY_STEPS if s != "ct"])
    if cfg.ct is not None and "ct" not in steps and not (cfg.output_dir / "ct" / "ct_values.json").is_file():
        steps = ["ct"] + steps                                  # density and emphysema volume from the CT
    if steps:
        log.info("building the model geometry: %s", " -> ".join(steps))
        run_steps(cfg, steps)
    if target:
        collapse = target_collapse_percent(cfg)
        log.info("collapse %% of the collapsed lung (inputs.collapsed): %.2f %%", collapse)
        coll = collapse_overrides(collapse)

    if params is None and from_fit is None and model != "fast" and E is None and cfg.physics.E_rule is not None:
        params = model_rules_path(model)                        # E from the rule: the model's own (fast: the config's)
        if collapse is None:
            collapse = 100.0 * (1.0 - cfg.physics.volume_ratio) # the rule needs the volume ratio: set
    if params is not None:
        check_rule_model(calibration.load_rule(params), model)

    phys = []
    if params is not None and p0 is not None:
        # pressure given: E is given too (checked above); the rule file still gives nu and the density
        rule = calibration.load_rule(params)
        phys = ["physics.tissue_density=%.6g" % rule["tissue_density"]] + (
            ["physics.materials.parenchyma.nu=%.6g" % rule["nu"]] if rule.get("nu") is not None else [])
        log.info("rule %s of %s with p0 given: E given, %s", rule["rule"], params, " ".join(phys))
    elif params is not None:
        if collapse is None:
            raise ValueError("params gives E from the collapse %: collapse is needed")
        rule = calibration.load_rule(params)
        cfg = load_config(config, base + coll + overrides, base_dir=base_dir)
        L = lung_extent(cfg) if rule["rule"] == "sg_rho" else None
        phys = calibration.rule_overrides(rule, collapse, cfg.physics.ct_density, L)
        log.info("rule %s of %s (%d patients): %s", rule["rule"], params, rule["n"], " ".join(phys))
    elif from_fit is not None:
        f = cfg.output_dir / "runs" / from_fit / "summary.json"
        if not f.is_file():
            raise ValueError("no fit run %s (%s)" % (from_fit, f))
        phys = fit_run_overrides(json.loads(f.read_text()), with_q0=collapse is None)
        log.info("physics of the fit run %s: %s", from_fit, " ".join(phys))
    if phys or target:
        cfg = load_config(config, base + phys + coll + overrides, base_dir=base_dir)
    ph = cfg.physics
    fitted = [p.name for p in (ph.E_Pa, ph.nu, ph.q0) if p is not None and p.fit]
    if fitted:
        log.warning("marked {fit: true} in the config, used at their init value: %s", ", ".join(fitted))
    if model != "fast" and params is None and from_fit is None and ph.E_rule is not None:
        raise ValueError("model %s with the built-in E rule of the model fast: give the collapse %%, E, or the "
                         "rule file of this model (params)" % model)
    if p0 is None and collapse is None and cfg.physics.p0_Pa is not None:
        p0 = cfg.physics.p0_Pa                         # driven by the config's physics.collapse p0_Pa
    return cfg, dict(collapse=collapse, p0=p0, E=E, model=model,
                     params=params if params is not None else model_rules_path(model))


def prediction_record(summary, collapse, p0, E, params, model="fast"):
    """How the run was driven, and the rules' estimate for it (to compare with what it reached)."""
    ph = summary.get("physics", {})
    rec = {"model": model, "driven_by": "p0" if p0 is not None else "collapse", "collapse_asked": collapse, "p0_asked": p0,
           "E_given": E, "emphysema": ph.get("emphysema"), "barrier": ph.get("barrier")}
    try:
        r = rules(params)
        rec["rules"] = r.get("source")
        if p0 is not None:
            rec["estimate"] = calibration.estimate(r, p0=p0, E=ph.get("E_Pa"))
        else:
            c = summary.get("collapse_percent") if collapse in (None, "target") else collapse
            rec["estimate"] = calibration.estimate(r, collapse_percent=c, E=ph.get("E_Pa"))
    except (ValueError, KeyError, OSError) as e:
        rec["estimate"] = None
        rec["estimate_error"] = str(e)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description="Predict the collapsed lung: forward run with the physics given")
    ap.add_argument("--config", help="patient JSON config (inputs.collapsed may be null)")
    drive = ap.add_mutually_exclusive_group()
    drive.add_argument("--collapse", metavar="PERCENT|target",
                       help="collapse %% (100 * (1 - V_collapsed / V_inflated)), or 'target' = that of inputs.collapsed")
    drive.add_argument("--p0", type=float, metavar="PA", help="released pressure p0 [Pa]: the collapse %% is the result")
    ap.add_argument("--E", type=float, metavar="PA", help="E [Pa] instead of the config's (with --p0: default %.0f Pa)" % PRESSURE_E_PA)
    ap.add_argument("--emphysema", choices=("yes", "no"),
                    help="does the CT show emphysema (your reading; needed unless the config sets physics.emphysema)")
    ap.add_argument("--ct-density", type=float, metavar="KG_M3", help="density of the inflated lung on the CT")
    ap.add_argument("--ct-emphysema", type=float, metavar="PERCENT", help="emphysema volume on the CT, LAA%%-950")
    ap.add_argument("--estimate", action="store_true",
                    help="print the rules' estimate (E, p0, collapse %%) for --collapse or --p0 --E, and exit")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--params", metavar="FILE", help="rule file of main_calibrate.py")
    src.add_argument("--from-fit", metavar="RUN", help="physics of this patient's fit run (output_dir/runs/RUN)")
    ap.add_argument("--run", default="predict", help="run name (output_dir/runs/<run>)")
    ap.add_argument("--frames", type=int, help="collapse sequence frames (0 = none; default: the config's)")
    ap.add_argument("--steps", nargs="+", choices=GEOMETRY_STEPS,
                    help="rebuild these geometry steps first (default: only when problem.npz is missing)")
    for name in ("tumour", "airways", "arteries", "veins"):
        ap.add_argument("--" + name, metavar="FILE", help="%s surface inside the lung, carried through the collapse "
                        "(inputs.%s; LPS/RAS tag as the lung)" % (name, name))
    ap.add_argument("--model", choices=tuple(MODEL_PRESETS) + tuple(MODEL_ALIASES), help="fast (default): the lung "
                    "alone, the structures passive, 10 mm; fraction: the trees (--airways --arteries --veins) "
                    "stiffen the lung, 3.5 mm; conforming: the same as tetrahedra of their own (research). Each with "
                    "its own rule file")
    ap.add_argument("--set", nargs="+", metavar="KEY=VALUE", default=[], help="override config keys")
    args = ap.parse_args(argv)
    if args.estimate:
        try:
            c = float(args.collapse) if args.collapse is not None else None
            e = estimate(collapse=c, p0=args.p0, E=args.E, params=args.params, model=args.model)
        except ValueError as err:
            sys.exit(str(err))
        print(json.dumps(e, indent=2))
        return
    if not args.config:
        sys.exit("--config is required (except with --estimate)")
    collapse = args.collapse
    if collapse is not None and collapse != "target":
        try:
            collapse = float(collapse)
        except ValueError:
            sys.exit("--collapse: a percentage or 'target'")
    try:
        run(args.config, collapse=collapse, params=args.params, from_fit=args.from_fit, frames=args.frames,
            run_name=args.run, steps=args.steps,
            overrides=args.set, p0=args.p0, E=args.E,
            emphysema=None if args.emphysema is None else args.emphysema == "yes", ct_density=args.ct_density,
            ct_emphysema=args.ct_emphysema, model=args.model,
            structures={k: getattr(args, k) for k in ("tumour", "airways", "arteries", "veins") if getattr(args, k)})
    except ValueError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
