"""eurelaps_lung configuration: one JSON file per patient.

    inputs      the segmented surfaces (inflated lung, optional collapsed lung, airways / vessels, optional
                tumour to track through the collapse)
    geometry, hilum, fem_setup    how the model is built from them
    physics     the collapse model: materials, E, density, gravity, uniform pressure, wall
    solver      the FEM core and its numerical options
    collapse    forward run (all physics given) -> collapsed lung
    fit         inverse run (the physics parameters marked "fit" are fitted to the collapsed lung)

A physical parameter (physics.E_Pa, physics.materials.parenchyma.nu, physics.collapse.q0) is either a number
(fixed) or {"fit": true, "init": ..., "bounds": [lo, hi]} (fitted by the fit step).

Path rules: data_dir / output_dir are relative to the JSON file; inputs are relative to data_dir,
outputs to output_dir; absolute paths are used as given. Keys starting with "_" are comments.
Unknown keys are errors.
"""

import copy
import json
from dataclasses import dataclass, field, fields
from pathlib import Path

SPACES = ("LPS", "RAS")

# direction of gravity in LPS (x: to the patient's left, y: posterior, z: superior)
POSITIONS = {"supine": (0.0, 1.0, 0.0), "prone": (0.0, -1.0, 0.0),
             "left_lateral": (1.0, 0.0, 0.0), "right_lateral": (-1.0, 0.0, 0.0)}
AXES = ("ap", "si", "ml")
# physics.gravity.turn: when the patient is moved from the position of the CT (reference) to that of the
# collapse (METHODOLOGY.md 3.3). Matters only when the two positions differ.
TURNS = {"inflated": "turned with the lung inflated and the pleura intact, then collapsed: the gradient of the "
                     "collapse position is released, no body force (the operating room)",
         "collapsing": "turned while collapsing: the gradient of the CT position is released, plus the body force "
                       "gamma (e_collapse - e_reference) (before 2026-12-02)"}


def released_direction(e_reference, e_collapse, turn):
    """The direction of gravity whose pleural gradient the collapse releases (physics.gravity "gradient"):
    the collapse position's when turned with the lung inflated, the CT's when turned while collapsing.
    Shared with the GNN features (fem.load.gravity_terms)."""
    if turn not in TURNS:
        raise ValueError("physics.gravity.turn: %s" % " | ".join(TURNS))
    return e_collapse if turn == "inflated" else e_reference
# physics.materials: the parenchyma (the lung: name, nu, params) and the material of each structure inside it,
# whose closed surface is inputs.<structure> (fem/structures.py, the one place that knows them):
#   "parenchyma" (default) = passive: the mechanics is the lung's, the mesh unchanged; the structure is carried
#                by the FEM displacement (tracked: fem/tumour.py)
#   {"name", "E_ratio" | "E_Pa", "nu", "params"} = a material of its own, in the mesh as
#                fem_setup.structures.representation says (REPRESENTATIONS; required, no default):
#                "conforming" = the mesh refined around the structure (fem/structure_grid.py), its tetrahedra
#                tagged (problem.npz tet_label = the index in STRUCTURES + 1; 0 = parenchyma; where structures
#                overlap, the first one) and given that material (torch core); still tracked
#                "embedded" = the trees only (not COMPACT): the fast mesh unchanged, each tree an axial 1D element
#                on its centreline (inputs.centrelines.<tree>, polylines with the radius) tied to the tets
#                (fem/embedded.py: E_ratio is used, the axial stiffness (E_ratio - 1) pi r^2 on top of the
#                parenchyma); the surface inputs.<tree> is still tracked
# The material (physics), the representation (mesh) and the solver numerics (solver, fem/solvers/device.py) are
# independent keys: a structure with a material of its own changes nothing else by itself. cfg.model is only
# the label of the result: "fast" (the lung alone, as validated) or "accurate" (some structure with a material
# of its own); predict --model accurate is the preset that writes the keys (predict.structure_overrides).
PARENCHYMA = "parenchyma"
STRUCTURES = ("tumour", "airways", "arteries", "veins")
COMPACT = ("tumour",)                             # tracked with centroid, depth, path (the trees: surfaces only)
MODELS = ("fast", "accurate")
REPRESENTATIONS = ("conforming", "embedded")


# ------------------------------------------------------------------------------------------------
# steps before the FEM
# ------------------------------------------------------------------------------------------------
@dataclass
class CheckInputsConfig:
    """Sanity check of the input surfaces (output_dir/checks). Needs the collapsed lung."""
    outside_tol_mm: float = 1.0        # collapsed points farther outside the inflated lung are flagged
    max_outside_fraction: float = 0.01 # warn above this fraction of flagged points
    notch_radius_mm: float = 5.0       # closing ball: notches narrower than ~2x this are found
    notch_depth_mm: float = 3.0        # points deeper than this in a notch are flagged
    max_notch_fraction: float = 0.005  # warn above this fraction of flagged points
    max_volume_ratio: float = 5.0      # warn if inflated / collapsed volume is larger
    raster_spacing_mm: float = 1.0     # voxel size of the notch check
    fail_on_warning: bool = False      # stop the pipeline on any finding
    collapsed: Path | None = None      # set from inputs
    inflated: Path | None = None
    structures: dict | None = None
    workdir: Path | None = None        # set to output_dir/checks


@dataclass
class SurfaceMeshConfig:
    """Slicer segmentation surface -> uniform, watertight triangle mesh (geometry step)."""
    input_space: str = "auto"          # auto (read file tag, else LPS) | LPS | RAS
    merge_tolerance: float = 1e-5      # [mm] welding of duplicate points
    pre_smooth_iters: int = 15         # Taubin, removes the segmentation staircase
    post_smooth_iters: int = 5         # Taubin, relaxes ACVD cluster boundaries
    smooth_pass_band: float = 0.1
    target_nodes: int = 480            # ACVD clusters ~= output nodes (closed surface: faces = 2*nodes - 4)
    max_faces: int = 1000              # hard ceiling; target_nodes is shrunk until it holds
    shrink_factor: float = 0.9
    max_remesh_attempts: int = 6
    min_points_per_cluster: int = 12   # source is subdivided until it is this dense
    max_subdivisions: int = 4
    hole_size: float = 1e4             # [mm] fill_holes size
    inflated_output: str = "lung_inflated_mesh.vtp"     # the model's surface (output_dir)
    collapsed_output: str = "lung_collapsed_mesh.vtp"   # the target surface (output_dir)
    output_space: str = "LPS"          # the collapse steps work in LPS
    inflated: Path | None = None       # set from inputs
    collapsed: Path | None = None
    outputs: dict | None = None        # set: {"inflated": path, "collapsed": path}

    def __post_init__(self):
        if self.input_space not in ("auto", *SPACES):
            raise ValueError("geometry.input_space must be auto, LPS or RAS")
        if self.output_space != "LPS":
            raise ValueError("geometry.output_space must be LPS (the collapse steps work in LPS)")


@dataclass
class HilumConfig:
    """Hilum = centroid of the rings where airways, arteries and veins enter the lung."""
    lung: str | Path | None = None     # "collapsed" | "inflated": the lung surface the trees enter;
                                       # None = collapsed if there is one, else inflated
    output: str | Path = "hilum_anchor.mrk.json"   # Slicer .mrk.json (output_dir)
    max_ring_distance_mm: float = 50.0 # warn if a hilar ring centre is farther than this from the hilum
    structures: dict | None = None     # set from inputs


@dataclass
class FemSetupConfig:
    """Model geometry for the FEM, independent of the core (output_dir/fem/setup/problem.npz)."""
    # clamp: surface triangles within (sphere radius x radius_factor) of each anchor point
    clamp_points: list = field(default_factory=lambda: ["hilum", "airways", "arteries", "veins"])
    clamp_radius_factor: float = 2.0
    clamp_min_points: int = 20         # the first ball grows until the clamp holds this many points (rank 3)
    clamp_growth: float = 1.1
    clamp_max_growth_steps: int = 10
    # volume mesh: Netgen, the surface triangles kept (Gmsh until 2026-11-18, analysis/results.md 7d)
    mesh_size_mm: float = 10.0         # Netgen maxh inside the lung
    mesh_optsteps3d: int = 10          # Netgen 3D optimisation steps (3 = Netgen's default leaves slivers)
    mesh_timeout_s: int = 300          # Netgen is killed after this time
    # wall: cavity the lung may not leave. "reference" = the inflated surface itself, a file name
    # (data_dir) = that closed surface, None = no wall
    wall: Path | str | None = "reference"
    wall_tol_mm: float = 5.0           # allowed motion beyond the wall (segmentation margin)
    wall_grid_mm: float | None = 1.5   # the wall as a smooth field (solver wall_update "potential"):
                                       # grid spacing of the signed distance; None = not built
    wall_grid_margin_mm: float = 30.0  # grid = wall bounding box + this (more than any outward motion)
    wall_smoothing_mm: float = 3.0     # Gaussian sigma: rounds the wall's corners by a few mm
    # Ward pressure regions of the target displacement (only for physics.perturbation regions;
    # needs the collapsed lung): numbers of regions, coarse -> fine. None = not computed
    regions: list | None = None
    regions_pos_weight: float = 0.3    # spatial compactness in Ward
    # structures with a material of their own (fem_setup.structures, fem/structure_grid.py): mesh refined
    # around them, element size at a medial point of local radius r = clip(size_factor x r, min_mm, max_mm);
    # r from the distance transform of the voxelised structure
    structures_voxel_mm: float = 0.75       # grid of the structures (radius, which tetrahedra are in one)
    structures_size_factor: float = 1.5
    structures_min_mm: float = 2.0
    structures_max_mm: float = 8.0
    structures_min_radius_mm: float = 0.75  # thinner branches: no refinement (their tetrahedra may still be tagged)
    structures_compact_elements: float = 3.0  # a compact one (COMPACT: the tumour): element size = the radius of
                                            # the ball of its volume / this, in all of it
    structures_grading: float = 0.3         # Netgen grading away from the structures (its default)
    structures_representation: str | None = None  # how the structures with a material of their own are in the
                                            # mesh: REPRESENTATIONS (required when there are any)
    structures_segment_mm: float = 2.0      # embedded: the centrelines resampled into segments of about this
    structures: dict | None = None     # set: {structure: path} of those with a material of their own
    reference: Path | None = None      # set: geometry outputs, hilum output
    target: Path | None = None
    anchor: Path | None = None
    workdir: Path | None = None        # set to output_dir/fem/setup

    def __post_init__(self):
        if self.wall_grid_mm is not None and (self.wall_grid_mm <= 0 or self.wall_grid_margin_mm <= 0
                                              or self.wall_smoothing_mm < 0):
            raise ValueError("fem_setup.wall: grid_mm and grid_margin_mm must be > 0, smoothing_mm >= 0")


# ------------------------------------------------------------------------------------------------
# physics
# ------------------------------------------------------------------------------------------------
@dataclass
class Param:
    """A physical parameter: fixed at `value`, or fitted from `value` (the initial one) within bounds."""
    name: str
    value: float
    fit: bool = False
    bounds: tuple = (-float("inf"), float("inf"))

    @classmethod
    def parse(cls, name, raw, bounds):
        """raw: number, or {"fit": bool, "init" | "value": number, "bounds": [lo, hi]}."""
        if isinstance(raw, bool) or not isinstance(raw, (int, float, dict)):
            raise ValueError("%s: a number, or {\"fit\": true, \"init\": ..., \"bounds\": [lo, hi]}" % name)
        if not isinstance(raw, dict):
            return cls(name, float(raw), False, tuple(bounds))
        raw = {k: v for k, v in raw.items() if not k.startswith("_")}
        unknown = sorted(set(raw) - {"fit", "init", "value", "bounds"})
        if unknown:
            raise ValueError("%s: unknown key(s) %s (fit, init, bounds)" % (name, ", ".join(unknown)))
        if "init" in raw and "value" in raw:
            raise ValueError("%s: give init or value, not both" % name)
        if "init" not in raw and "value" not in raw:
            raise ValueError("%s: needs init (the start value of the fit)" % name)
        b = tuple(float(v) for v in raw.get("bounds", bounds))
        v = float(raw.get("init", raw.get("value")))
        fit = bool(raw.get("fit", True))
        if len(b) != 2 or not b[0] < b[1]:
            raise ValueError("%s.bounds: [lo, hi] with lo < hi" % name)
        if fit and not b[0] <= v <= b[1]:
            raise ValueError("%s: init %g outside its bounds %s" % (name, v, list(b)))
        return cls(name, v, fit, b)


@dataclass
class PhysicsConfig:
    """The collapse model (METHODOLOGY.md): compressible hyperelastic lung, clamped at the hilum,
    loaded by the pleural pressure it loses in the pneumothorax,

        p / E = q0 + gamma (h - h_mean) [+ perturbation],     gamma = tissue_density g / E,

    h = height against gravity in the reference position, plus the wall as contact. With different
    reference and collapse positions the weight's change is a body force gamma (e_collapse - e_reference)."""
    material: str = "neo_hookean"      # the parenchyma's (physics.materials.parenchyma): solvers/materials.py
    material_params: dict = field(default_factory=dict)  # (torch core); the other cores: neo_hookean
    nu: Param = None                   # Poisson's ratio of the parenchyma
    materials: dict = field(default_factory=dict)  # structure -> "parenchyma" | {name, E_Pa, nu, params}
    E_Pa: Param = None                 # effective Young's modulus of the parenchyma [Pa]
    tissue_density: float = 200.0      # mean density of the inflated lung in the model [kg/m3]: the pleural gradient
                                       # 0.2 cmH2O/cm (Milic-Emili 1966) / g; 250 until 2026-11-17
    ct_density: float | None = None    # the same measured on the patient's CT [kg/m3] (scripts/ct_density.py):
                                       # report only, E and p0 rescaled to it (only density / E is identified)
    emphysema: bool | None = None      # the patient has emphysema: given by the user (visual check of the CT)
    ct_emphysema: float | None = None  # emphysema index LAA%-950 of the patient's CT [%] (scripts/ct_density.py):
                                       # its volume, used by the barrier only when emphysema is true
    barrier: dict | None = None        # compression limit (METHODOLOGY.md 3.4.1): {phi, stiffness, onset, ...}
    E_rule: dict | None = None         # E from the collapse % (E_Pa {"rule": "collapse"}): {a, b, collapse_percent}
    gravity: dict | None = None        # None = no gravity term, else {"reference": e_A, "collapse": e_B,
                                       # "names": (..), "turn": .., "gradient": e_G}: unit vectors of gravity
                                       # in LPS; e_G = the direction of the released pleural gradient (TURNS)
    q0: Param | None = None            # uniform p/E (the released recoil pressure / E)
    p0_Pa: float | None = None         # ... or given in Pa (q0 = p0 / E), forward only
    volume_ratio: float | None = None  # ... or found so that V_collapsed / V_inflated is this, forward only
    wall_stiffness: float = 20.0       # wall penalty [E per mm of penetration]
    wall_eps: float = 0.5              # width [mm] of the smooth start of the penalty
    # diagnostic perturbation on top of the physical load, fit only: free linear slopes along
    # anatomical axes (ap + = anterior, si + = superior, ml + = lateral) or one p/E per Ward region
    gradient_axes: list = field(default_factory=list)
    regions: list | None = None        # region counts (levels, coarse -> fine) among fem_setup.regions
    regions_reg: float = 1.0           # smoothness between adjacent regions [mm per unit p/E]

    @property
    def fitted(self):
        """Names of what the fit step fits."""
        out = [p.name for p in (self.q0, self.E_Pa, self.nu) if p is not None and p.fit]
        return out + ["slope_" + a for a in self.gradient_axes] + (["regions"] if self.regions else [])


def _position(name, v):
    if isinstance(v, str):
        if v not in POSITIONS:
            raise ValueError("%s: one of %s, or a vector [x, y, z] in LPS" % (name, ", ".join(POSITIONS)))
        return POSITIONS[v], v
    try:
        vec = tuple(float(c) for c in v)
    except TypeError:
        vec = ()
    n = sum(c * c for c in vec) ** 0.5
    if len(vec) != 3 or n == 0:
        raise ValueError("%s: one of %s, or a non-zero vector [x, y, z] in LPS" % (name, ", ".join(POSITIONS)))
    return tuple(c / n for c in vec), "custom"


def _clean(raw, name, known):
    """raw dict without comment keys, unknown keys rejected."""
    if not isinstance(raw, dict):
        raise ValueError("'%s' must be a section {...}" % name)
    raw = {k: v for k, v in raw.items() if not k.startswith("_")}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ValueError("unknown key(s) in '%s': %s" % (name, ", ".join(unknown)))
    return raw


# E from the collapse % (prediction rule, analysis/results.md 5f, 7d): log10 E = a + b * collapse %. The rule
# is a file, not code: eurelaps_lung/data/rules.json (written by main_calibrate.py --make-default; until
# 2026-11-18 these were constants here), or the file of $EURELAPS_RULES. The names below are that file's
# values when the package is imported (for the tests and the Slicer extension); {"rule": "collapse"} reads
# the file in use each time a config is loaded.
def _rules_in_use():
    from .calibration import load_rules
    return load_rules()


def _rule_info(r):
    """What the rule was fitted on (shown by the Slicer extension: outside the range it is an extrapolation)."""
    return dict(patients=r.get("n"), collapse_percent_range=tuple(r.get("collapse_range", (None, None))),
                residual_sd_log10=r.get("residual_sd"), nu=r.get("nu"), tissue_density=r.get("tissue_density"),
                positions=tuple(r.get("positions", ("supine", "supine"))), mesher=r.get("mesher"),
                fits=r.get("fit_run"), date=r.get("created"), source=r.get("source"))


_RULES = _rules_in_use()
E_RULE_A, E_RULE_B = float(_RULES["a"]), float(_RULES["b"])
E_RULE_INFO = _rule_info(_RULES)


def _E_rule(raw, volume_ratio):
    """physics.E_Pa {"rule": "collapse", "a": .., "b": ..} -> (E, record); needs collapse.volume_ratio."""
    r = _clean(raw, "physics.E_Pa", ("rule", "a", "b"))
    if r.get("rule") != "collapse":
        raise ValueError('physics.E_Pa: {"rule": "collapse"} is the only rule')
    if volume_ratio is None:
        raise ValueError('physics.E_Pa {"rule": "collapse"} gives E from the collapse %, but the collapse is given '
                         'as a pressure (physics.collapse p0_Pa / q0): give E as a number (predict --E, '
                         'predict.run(E=...))')
    if "a" in r and "b" in r:
        a, b = float(r["a"]), float(r["b"])
    else:
        rules = _rules_in_use()
        if rules["rule"] != "E":
            raise ValueError('physics.E_Pa {"rule": "collapse"}: the rule file %s is a %s rule (needs the CT '
                             'density): use main_predict.py --params' % (rules.get("source"), rules["rule"]))
        a, b = float(rules["a"]), float(rules["b"])
    c = 100.0 * (1.0 - volume_ratio)
    return 10.0 ** (a + b * c), dict(rule="collapse", a=a, b=b, collapse_percent=c)


def _barrier(raw, p):
    """physics.barrier -> {phi, stiffness, onset, source, ...}. phi a number, or "ct":
    phi = ct_density / tissue_density [+ trapped_fraction * ct_emphysema / 100 if physics.emphysema]
    (tissue + air trapped by emphysema). physics.emphysema (yes / no) is the user's call: the CT index
    does not separate the mild cases (analysis/emphysema_review.md)."""
    b = _clean(raw, "physics.barrier", ("phi", "tissue_density", "trapped_fraction", "stiffness", "onset"))
    phi = b.get("phi", "ct")
    out = dict(stiffness=float(b.get("stiffness", 1.0)), onset=float(b.get("onset", 0.1)))
    if phi == "ct":
        if p.emphysema is None:
            raise ValueError('physics.barrier phi "ct" needs physics.emphysema: true or false, from the CT (does the '
                             'patient have emphysema?)')
        if p.ct_density is None or (p.emphysema and p.ct_emphysema is None):
            # the CT values come from the `ct` step (inputs.ct), which may run later in this process:
            # resolved there (resolve_barrier); the solver refuses an unresolved barrier
            return dict(out, phi=None, source="ct", pending=True, raw=dict(b))
        from .ct import TISSUE_DENSITY, TRAPPED_FRACTION
        td = float(b.get("tissue_density", TISSUE_DENSITY))
        tf = float(b.get("trapped_fraction", TRAPPED_FRACTION))
        if td <= 0 or not 0.0 <= tf <= 1.0:
            raise ValueError("physics.barrier: tissue_density > 0, trapped_fraction in [0, 1]")
        phi_t = p.ct_density / td
        phi_e = tf * p.ct_emphysema / 100.0 if p.emphysema else 0.0
        out.update(phi=phi_t + phi_e, phi_tissue=phi_t, phi_trapped=phi_e, tissue_density=td, trapped_fraction=tf,
                   source="ct")
    else:
        if set(b) & {"tissue_density", "trapped_fraction"}:
            raise ValueError("physics.barrier: tissue_density / trapped_fraction only with phi \"ct\"")
        out.update(phi=float(phi), source="given")
    if not (0.0 < out["phi"] < 1.0 and out["stiffness"] > 0.0 and 0.0 < out["onset"] < 1.0 - out["phi"]):
        raise ValueError("physics.barrier: needs 0 < phi < 1 (got %.3f), stiffness > 0, 0 < onset < 1 - phi"
                         % out["phi"])
    return out


def resolve_barrier(physics):
    """Recompute a pending physics.barrier "ct" now that ct_density / ct_emphysema are known (the `ct` step)."""
    b = physics.barrier
    if b is not None and b.get("pending"):
        physics.barrier = _barrier(b["raw"], physics)
    return physics.barrier


def _material(raw, name):
    """A structure's material: "parenchyma", or its own {name, E_Pa (absolute, Pa) | E_ratio (times the
    parenchyma's E), nu, params}. With E_ratio the structure's stiffness relative to the parenchyma is fixed,
    so E can be fitted; with E_Pa it changes with E, so E must be fixed."""
    if raw == PARENCHYMA:
        return PARENCHYMA
    if not isinstance(raw, dict):
        raise ValueError("physics.materials.%s: \"parenchyma\" (passive) or {\"name\": \"neo_hookean\", \"E_Pa\" or "
                         "\"E_ratio\": ..., \"nu\": ...}" % name)
    m = _clean(raw, "physics.materials." + name, ("name", "E_Pa", "E_ratio", "nu", "params"))
    if ("E_Pa" in m) == ("E_ratio" in m) or "nu" not in m:
        raise ValueError("physics.materials.%s needs nu and one of E_Pa (absolute, Pa) or E_ratio (times the "
                         "parenchyma's E)" % name)
    key = "E_Pa" if "E_Pa" in m else "E_ratio"
    E, nu = float(m[key]), float(m["nu"])
    if E <= 0 or not 0.0 <= nu < 0.5:
        raise ValueError("physics.materials.%s: %s > 0 and 0 <= nu < 0.5" % (name, key))
    return {"name": m.get("name", "neo_hookean"), key: E, "nu": nu, "params": dict(m.get("params", {}))}


def _materials(raw, p):
    """physics.materials -> p.material, p.material_params, p.nu (the parenchyma) and p.materials (each
    structure of STRUCTURES: "parenchyma" unless the config gives it a material of its own)."""
    raw = _clean(raw, "physics.materials", (PARENCHYMA,) + STRUCTURES)
    mat = raw.get(PARENCHYMA, {})
    if not isinstance(mat, dict):
        raise ValueError("physics.materials.parenchyma: {\"name\": ..., \"nu\": ..., \"params\": {...}}")
    mat = _clean(mat, "physics.materials.parenchyma", ("name", "nu", "params"))
    p.material, p.material_params = mat.get("name", "neo_hookean"), dict(mat.get("params", {}))
    p.nu = Param.parse("physics.materials.parenchyma.nu", mat.get("nu", 0.30), (0.05, 0.45))
    p.materials = {s: _material(raw.get(s, PARENCHYMA), s) for s in STRUCTURES}


def _physics(raw):
    if "material" in (raw or {}):
        raise ValueError("physics.material: renamed physics.materials.parenchyma in 0.4.0 (same keys: name, nu, "
                         "params), next to the materials of the structures (physics.materials.tumour)")
    raw = _clean(raw, "physics", ("materials", "E_Pa", "tissue_density", "ct_density", "emphysema", "ct_emphysema", "barrier",
                                  "gravity", "collapse", "wall", "perturbation"))
    p = PhysicsConfig()
    _materials(raw.get("materials", {}), p)
    E_raw = raw.get("E_Pa", 1360.0)
    if not (isinstance(E_raw, dict) and "rule" in E_raw):
        p.E_Pa = Param.parse("physics.E_Pa", E_raw, (300.0, 10000.0))
    p.tissue_density = float(raw.get("tissue_density", 200.0))
    if raw.get("ct_density") is not None:
        p.ct_density = float(raw["ct_density"])
        if p.ct_density <= 0:
            raise ValueError("physics.ct_density must be > 0 [kg/m3]")
    if raw.get("emphysema") is not None:
        if not isinstance(raw["emphysema"], bool):
            raise ValueError("physics.emphysema: true or false (the user's reading of the CT)")
        p.emphysema = raw["emphysema"]
    if raw.get("ct_emphysema") is not None:
        p.ct_emphysema = float(raw["ct_emphysema"])
        if not 0.0 <= p.ct_emphysema <= 100.0:
            raise ValueError("physics.ct_emphysema: LAA%-950 in [0, 100] %")
    if raw.get("barrier") is not None:
        p.barrier = _barrier(raw["barrier"], p)
    g = raw.get("gravity", "supine")
    if g is not None:
        if not isinstance(g, dict):
            g = dict(reference=g, collapse=g)
        g = _clean(g, "physics.gravity", ("reference", "collapse", "turn"))
        if "reference" not in g:
            raise ValueError("physics.gravity: needs reference (the position of the inflated CT)")
        eA, nA = _position("physics.gravity.reference", g["reference"])
        eB, nB = _position("physics.gravity.collapse", g.get("collapse", g["reference"]))
        turn = g.get("turn", "inflated")
        if turn not in TURNS:
            raise ValueError("physics.gravity.turn: %s" % " | ".join('"%s" (%s)' % kv for kv in TURNS.items()))
        # the pleural gradient released by the collapse: along the collapse position when the patient was
        # turned with the lung inflated (no body force), else along the reference one (+ body force).
        # Same position (supine -> supine): both are the same load.
        p.gravity = dict(reference=eA, collapse=eB, names=(nA, nB), turn=turn,
                         gradient=released_direction(eA, eB, turn))
    c = _clean(raw.get("collapse", {"q0": {"fit": True, "init": 0.3}}), "physics.collapse",
               ("q0", "p0_Pa", "volume_ratio"))
    if len(c) != 1:
        raise ValueError("physics.collapse: exactly one of q0, p0_Pa, volume_ratio")
    if "q0" in c:
        p.q0 = Param.parse("physics.collapse.q0", c["q0"], (-1.0, 3.0))
    elif "p0_Pa" in c:
        p.p0_Pa = float(c["p0_Pa"])
    else:
        p.volume_ratio = float(c["volume_ratio"])
        if not 0.0 < p.volume_ratio <= 1.0:
            raise ValueError("physics.collapse.volume_ratio: V_collapsed / V_inflated in (0, 1]")
    if p.E_Pa is None:                                          # E from the collapse % (needs volume_ratio)
        E, p.E_rule = _E_rule(E_raw, p.volume_ratio)
        p.E_Pa = Param("physics.E_Pa", E, False, (300.0, 10000.0))
    if p.E_Pa.value <= 0 or p.tissue_density <= 0 or not 0.0 < p.nu.value < 0.5:
        raise ValueError("physics: E_Pa and tissue_density must be > 0, nu in (0, 0.5)")
    w = _clean(raw.get("wall", {}), "physics.wall", ("stiffness", "eps"))
    p.wall_stiffness, p.wall_eps = float(w.get("stiffness", 20.0)), float(w.get("eps", 0.5))
    pert = raw.get("perturbation")
    if pert is not None:
        pert = _clean(pert, "physics.perturbation", ("gradient", "regions", "reg"))
        if ("gradient" in pert) == ("regions" in pert):
            raise ValueError("physics.perturbation: either gradient (axes) or regions (levels)")
        if "gradient" in pert:
            axes = list(pert["gradient"])
            if not axes or any(a not in AXES for a in axes) or len(set(axes)) != len(axes):
                raise ValueError("physics.perturbation.gradient: distinct axes among ap, si, ml")
            p.gradient_axes = axes
        else:
            p.regions = [int(k) for k in pert["regions"]]
            if not p.regions:
                raise ValueError("physics.perturbation.regions: the region counts, e.g. [1, 4, 8]")
            p.regions_reg = float(pert.get("reg", 1.0))
    if p.E_Pa.fit and p.gravity is None:
        raise ValueError("physics.E_Pa cannot be fitted without gravity: shapes fix only p / E, and E enters "
                         "through the gravity gradient")
    if p.gravity is not None and "ap" in p.gradient_axes and abs(p.gravity["gradient"][1]) > 0.99:
        raise ValueError("physics.perturbation.gradient 'ap' is the gravity axis of this position: fit "
                         "physics.E_Pa instead, or set gravity to null for a free ap slope")
    return p


# ------------------------------------------------------------------------------------------------
# solver, runs
# ------------------------------------------------------------------------------------------------
@dataclass
class SolverConfig:
    core: str = "torch"                # core in eurelaps_lung/fem/solvers, or "module:Class"
    options: dict = field(default_factory=dict)   # passed to the core (see solvers/nodal.py)


@dataclass
class CollapseConfig:
    """Forward run: every physics parameter given."""
    sequence_frames: int = 0           # > 0: also write the collapse sequence (load ramped 0 -> 100 %)
    volume_tol: float = 0.005          # physics.collapse.volume_ratio: accepted error of the ratio
    max_search_solves: int = 15


@dataclass
class FitConfig:
    """Inverse run: the physics parameters marked "fit" (and the perturbation) are fitted to the
    collapsed lung by bounded least squares on the surface distance, both directions."""
    symmetric_weight: float = 1.0      # weight of the target -> fitted term (0 = fitted -> target only)
    best_by: str = "rms"               # the result is the state of lowest "rms" (what the optimiser
                                       # minimises) or lowest "mean" distance
    slope_bound: float = 4.0           # bound on |slope| of physics.perturbation.gradient [p/E across the lung]
    sign_check_q: float = 0.2          # p/E of the initial check that q > 0 collapses
    target_error_mm: float = 2.5       # stop when the error reaches this
    time_budget_min: float = 240.0
    hard_grace_min: float = 10.0       # watchdog kills the run at budget + grace
    lsq_ftol: float = 1e-6             # stop on relative change of the cost
    lsq_xtol: float = 1e-6             # stop on relative change of the parameters
    lsq_gtol: float = 1e-8             # stop on the gradient norm
    # per level: stop when its best error improved by less than level_min_improve (relative) over
    # the last level_patience optimiser iterations
    level_patience: int = 3
    level_min_improve: float = 0.005
    # whole fit (regions): stop when fit_patience levels in a row improve by less than fit_min_improve
    fit_patience: int = 2
    fit_min_improve: float = 0.02

    def __post_init__(self):
        if self.best_by not in ("mean", "rms"):
            raise ValueError("fit.best_by must be mean or rms")
        if self.symmetric_weight < 0.0:
            raise ValueError("fit.symmetric_weight must be >= 0")


@dataclass
class PipelineConfig:
    patient: str
    data_dir: Path
    output_dir: Path
    steps: list
    source: Path | None                # the JSON file this was read from (None: a dict)
    run_name: str
    inflated: Path                     # inputs
    collapsed: Path | None
    structures: dict
    setup_dir: Path                    # output_dir/fem/setup
    run_dir: Path                      # output_dir/runs/<run_name>
    check_inputs: CheckInputsConfig
    geometry: SurfaceMeshConfig
    hilum: HilumConfig
    fem_setup: FemSetupConfig
    physics: PhysicsConfig
    solver: SolverConfig
    collapse: CollapseConfig
    fit: FitConfig
    ct: Path | None = None             # inputs.ct: the CT image (the `ct` step measures density and emphysema)
    contralateral: list = field(default_factory=list)   # inputs.contralateral: surfaces of the other lung
    inside: dict = field(default_factory=dict)  # inputs.<structure>: {structure: closed surface inside the
                                       # parenchyma} (STRUCTURES), material physics.materials.<structure>
    centrelines: dict = field(default_factory=dict)  # inputs.centrelines: {tree: centreline (polylines + radius)}
    raw: dict | None = None            # the config as read, overrides applied (logged by runner.start)

    @property
    def tumour(self):
        return self.inside.get("tumour")

    @property
    def own_materials(self):
        """{structure: material} of the given structures with a material of their own."""
        return {k: self.physics.materials[k] for k in self.inside if self.physics.materials[k] != PARENCHYMA}

    @property
    def representation(self):
        """How the structures with a material of their own are in the model (REPRESENTATIONS; None: none)."""
        return self.fem_setup.structures_representation if self.own_materials else None

    @property
    def model(self):
        """"accurate" when some given structure has a material of its own, else "fast"."""
        return "accurate" if self.own_materials else "fast"

    def solver_options(self, core=None):
        """Options for the core: solver.options plus what physics decides (wall stiffness, material).
        core: another core than solver.core (validation scripts): the options it does not accept
        are dropped (solvers.options_for)."""
        from .fem.solvers import get_solver, options_for
        o = dict(self.solver.options, wall_stiffness=self.physics.wall_stiffness, wall_eps=self.physics.wall_eps)
        if core is not None and core != self.solver.core:
            o = options_for(core, o, self.solver.core)
        keys = get_solver(core or self.solver.core).accepted_options()
        if keys is None or "material" in keys:
            o.update(material=self.physics.material, material_params=self.physics.material_params)
        elif self.physics.material != "neo_hookean" or self.physics.material_params:
            raise ValueError("solver '%s' has only the neo_hookean material (physics.materials.parenchyma: %s)"
                             % (core or self.solver.core, self.physics.material))
        b = self.physics.barrier
        if b is not None and b.get("pending"):
            raise ValueError("physics.barrier \"ct\" needs physics.ct_density%s: give inputs.ct (the `ct` step "
                             "measures them, also run by main_fit / main_predict before the model geometry) or "
                             "set them in physics" % (" and ct_emphysema" if self.physics.emphysema else ""))
        if b is not None:
            if keys is not None and "barrier" not in keys:
                raise ValueError("solver '%s' has no compression barrier (physics.barrier): use torch or warp"
                                 % (core or self.solver.core))
            o["barrier"] = dict(phi=b["phi"], stiffness=b["stiffness"], onset=b["onset"])
        if self.model == "accurate":
            if keys is not None and "structure_materials" not in keys:
                raise ValueError("structures with a material of their own (a material per tetrahedron) need the "
                                 "torch core, not '%s'" % (core or self.solver.core))
            from .fem.structures import solver_embedded, solver_materials
            # the numerics stay the config's and the platform's (fem/solvers/device.py): the modified Newton
            # (solver.options.newton_reuse) is not switched on by the structures (on the server GPU it made
            # patient_2's first solve fail, 2026-12-11; NEXT.md)
            if self.representation == "embedded":
                if keys is not None and "embedded" not in keys:
                    raise ValueError("embedded trees need a nodal core (torch, warp), not '%s'" % (core or self.solver.core))
                o["embedded"] = solver_embedded(self)
            else:
                o["structure_materials"] = solver_materials(self)
        return o


def setup_name(representation, structures):
    """The setup folder of a model with structures of their own, named from its content (representation and
    structures) so that variants do not overwrite each other: setup_conforming_airways-arteries-veins. The mesh
    settings and the structures' files are checked against setup_summary.json (structures.setup_mismatch)."""
    return "setup_%s_%s" % (representation, "-".join(s for s in STRUCTURES if s in structures))


def _section(cls, raw, name, rename=None):
    """Build a dataclass from its JSON dict, rejecting unknown keys (typos)."""
    known = {f.name for f in fields(cls)}
    raw = _clean(raw, name, known | set(rename or ()))
    for old, new in (rename or {}).items():
        if old in raw:
            raw[new] = raw.pop(old)
    try:
        return cls(**raw)
    except TypeError as e:
        raise ValueError("section '%s': %s" % (name, e)) from None


def apply_overrides(raw, overrides):
    """overrides: ["section.key=value", ...] (value parsed as JSON, else taken as a string), e.g.
    physics.E_Pa=1000, physics.collapse={"volume_ratio":0.5}, solver.wall_update=outer, run_name=x.
    Missing intermediate sections are created."""
    for item in overrides or ():
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError("--set %s: expected key=value" % item)
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        *parents, last = key.split(".")
        node = raw
        for k in parents:
            if k not in node or node[k] is None:
                node[k] = {}
            if not isinstance(node[k], dict):
                raise ValueError("--set %s: '%s' is not a section of the config" % (item, k))
            node = node[k]
        node[last] = value                     # unknown keys are rejected later, as in the file
    return raw


TOP = ("patient", "data_dir", "output_dir", "steps", "run_name", "inputs", "check_inputs", "geometry",
       "hilum", "fem_setup", "physics", "solver", "collapse", "fit")
STEP_NAMES = ("ct", "check_inputs", "geometry", "hilum", "fem_setup", "collapse", "fit")


def _with_ct_values(physics_raw, output_dir):
    """physics with ct_density / ct_emphysema from output_dir/ct/ct_values.json (the `ct` step) where the
    config does not set them (a value in the config wins)."""
    f = output_dir / "ct" / "ct_values.json"
    if not isinstance(physics_raw, dict) or not f.is_file():
        return physics_raw
    v = json.loads(f.read_text())
    out = dict(physics_raw)
    for k in ("ct_density", "ct_emphysema"):
        if out.get(k) is None and v.get(k) is not None:
            out[k] = round(float(v[k]), 3)
    return out


def load_config(source, overrides=None, base_dir=None):
    """source: a JSON file, or the config as a dict (relative data_dir / output_dir are then taken
    from base_dir, default the current folder). overrides: see apply_overrides."""
    if isinstance(source, dict):
        path, base = None, Path(base_dir or ".").resolve()
        raw = copy.deepcopy(source)
    else:
        path = Path(source).resolve()
        base = Path(base_dir).resolve() if base_dir else path.parent
        raw = json.loads(path.read_text())
    raw = _clean(apply_overrides(raw, overrides), "the config", TOP)
    for k in ("patient", "data_dir", "output_dir", "inputs"):
        if k not in raw:
            raise ValueError("the config needs '%s'" % k)
    data_dir = (base / raw["data_dir"]).resolve()
    output_dir = (base / raw["output_dir"]).resolve()
    steps = list(raw.get("steps", []))
    bad = sorted(set(steps) - set(STEP_NAMES))
    if bad:
        raise ValueError("unknown step(s) %s (available: %s)" % (", ".join(bad), ", ".join(STEP_NAMES)))
    run_name = str(raw.get("run_name", "run"))
    if not run_name or "/" in run_name or "\\" in run_name:
        raise ValueError("run_name must be a plain folder name")

    if "model" in raw:
        raise ValueError("model: no longer a key (0.5.0): the model is accurate when a structure (inputs.<structure>) "
                         "has a material of its own (physics.materials.<structure>: {\"E_Pa\" or \"E_ratio\", \"nu\"})")
    if "trees" in (raw["inputs"] or {}):
        raise ValueError("inputs.trees: the trees are structures like the tumour (0.5.0): inputs.airways, "
                         "inputs.arteries, inputs.veins")
    inp = _clean(raw["inputs"], "inputs", ("inflated", "collapsed", "structures", "ct", "contralateral", "centrelines")
                 + STRUCTURES)
    if "inflated" not in inp:
        raise ValueError("inputs.inflated (the inflated lung surface) is required")
    inflated = data_dir / inp["inflated"]
    collapsed = data_dir / inp["collapsed"] if inp.get("collapsed") else None
    structures = {k: data_dir / v for k, v in (inp.get("structures") or {}).items()}
    ct = data_dir / inp["ct"] if inp.get("ct") else None
    inside = {k: data_dir / inp[k] for k in STRUCTURES if inp.get(k)}
    centrelines = {k: data_dir / v for k, v in _clean(inp.get("centrelines") or {}, "inputs.centrelines",
                                                       tuple(s for s in STRUCTURES if s not in COMPACT)).items()}
    contra = inp.get("contralateral") or []
    contralateral = [data_dir / f for f in ([contra] if isinstance(contra, str) else contra)]

    check = _section(CheckInputsConfig, raw.get("check_inputs", {}), "check_inputs")
    check.collapsed, check.inflated, check.structures = collapsed, inflated, dict(structures)
    check.workdir = output_dir / "checks"

    geometry = _section(SurfaceMeshConfig, raw.get("geometry", {}), "geometry")
    geometry.inflated, geometry.collapsed = inflated, collapsed
    geometry.outputs = dict(inflated=output_dir / geometry.inflated_output,
                            collapsed=output_dir / geometry.collapsed_output)

    hilum = _section(HilumConfig, raw.get("hilum", {}), "hilum")
    if hilum.lung is None:
        hilum.lung = "collapsed" if collapsed is not None else "inflated"
    if hilum.lung not in ("collapsed", "inflated") or (hilum.lung == "collapsed" and collapsed is None):
        raise ValueError("hilum.lung must be inflated, or collapsed when inputs.collapsed is given")
    hilum.lung = collapsed if hilum.lung == "collapsed" else inflated
    hilum.structures = dict(structures)
    hilum.output = output_dir / hilum.output

    gone = sorted(set(raw.get("fem_setup", {})) & {"mesher", "gmsh_timeout_s", "netgen_maxh_mm", "netgen_optsteps3d"})
    if gone:
        raise ValueError("fem_setup: %s removed with gmsh (2026-11-18): the mesher is Netgen, mesh_size_mm is its "
                         "maxh (10), mesh_optsteps3d, mesh_timeout_s" % ", ".join(gone))
    fs = dict(_clean(raw.get("fem_setup", {}), "fem_setup", ("clamp", "wall", "mesh_size_mm", "mesh_optsteps3d",
                                                                "mesh_timeout_s", "regions", "structures")))
    st = _clean(fs.pop("structures", {}), "fem_setup.structures", ("representation", "segment_mm", "voxel_mm", "size_factor",
                                                                   "min_mm", "max_mm", "min_radius_mm",
                                                                   "compact_elements", "grading"))
    fs.update({"structures_" + k: v for k, v in st.items()})
    clamp = _clean(fs.pop("clamp", {}), "fem_setup.clamp", ("points", "radius_factor", "min_points", "growth", "max_growth_steps"))
    wall = _clean(fs.pop("wall", {}), "fem_setup.wall", ("surface", "tol_mm", "grid_mm", "grid_margin_mm", "smoothing_mm"))
    regions = _clean(fs.pop("regions", None) or {}, "fem_setup.regions", ("levels", "pos_weight"))
    fs.update({"clamp_" + k: v for k, v in clamp.items()})
    fs.update({("wall" if k == "surface" else "wall_" + k): v for k, v in wall.items()})
    if "levels" in regions:
        fs["regions"] = regions["levels"]
    if "pos_weight" in regions:
        fs["regions_pos_weight"] = regions["pos_weight"]
    fem_setup = _section(FemSetupConfig, fs, "fem_setup")
    if fem_setup.wall is not None and fem_setup.wall != "reference":
        fem_setup.wall = data_dir / fem_setup.wall
    fem_setup.reference = output_dir / geometry.inflated_output
    fem_setup.target = output_dir / geometry.collapsed_output if collapsed is not None else None
    fem_setup.anchor = hilum.output
    fem_setup.workdir = output_dir / "fem" / "setup"

    physics = _physics(_with_ct_values(raw.get("physics", {}), output_dir))
    own = {k: v for k, v in inside.items() if physics.materials[k] != PARENCHYMA}
    if own:                                                 # its own mesh, the fast setup untouched
        rep = fem_setup.structures_representation
        if rep not in REPRESENTATIONS:
            raise ValueError("%s with a material of their own: fem_setup.structures.representation must say how they "
                             "are in the mesh: %s (got %r)" % (", ".join(own), " | ".join(REPRESENTATIONS), rep))
        if rep == "embedded":
            compact = [k for k in own if k in COMPACT]
            if compact:
                raise ValueError("%s: a compact structure cannot be embedded (no centreline): give it "
                                 "\"parenchyma\" or use the conforming representation" % ", ".join(compact))
            missing = [k for k in own if k not in centrelines]
            if missing:
                raise ValueError("%s embedded: inputs.centrelines.<tree> (polylines with the radius) is required"
                                 % ", ".join(missing))
            absolute = [k for k in own if "E_ratio" not in physics.materials[k]]
            if absolute:
                raise ValueError("%s embedded: give E_ratio (an axial element is stiffness relative to the "
                                 "parenchyma), not E_Pa" % ", ".join(absolute))
            if not fem_setup.structures_segment_mm > 0:
                raise ValueError("fem_setup.structures.segment_mm must be > 0")
        if not 0 < fem_setup.structures_min_mm <= fem_setup.structures_max_mm or fem_setup.structures_voxel_mm <= 0 \
                or fem_setup.structures_compact_elements <= 0:
            raise ValueError("fem_setup.structures: 0 < min_mm <= max_mm, voxel_mm > 0, compact_elements > 0")
        absolute = [k for k in own if "E_Pa" in physics.materials[k]]
        if physics.E_Pa is not None and physics.E_Pa.fit and absolute:
            raise NotImplementedError("E fitted with structures of absolute E (%s): their stiffness relative to the "
                                      "parenchyma changes with E (not implemented yet); fix E, or give them "
                                      "E_ratio (times the parenchyma's E) instead of E_Pa" % ", ".join(absolute))
        if rep == "conforming":                             # embedded: the fast mesh and setup, unchanged
            fem_setup.structures = own
            fem_setup.workdir = output_dir / "fem" / setup_name(rep, own)
    if physics.regions and fem_setup.regions is None:
        fem_setup.regions = list(physics.regions)           # the setup computes what the physics asks for
    if fem_setup.regions is not None and collapsed is None:
        raise ValueError("pressure regions need the collapsed lung (inputs.collapsed)")

    s = raw.get("solver", {})
    if not isinstance(s, dict):
        raise ValueError("'solver' must be a section {...}")
    s = {k: v for k, v in s.items() if not k.startswith("_")}       # the core rejects unknown options
    solver = SolverConfig(core=s.pop("core", "torch"), options=s)
    for k in ("wall_stiffness", "wall_eps", "material", "material_params", "barrier"):
        if k in solver.options:
            raise ValueError("solver.%s: set it in physics (wall.stiffness, wall.eps, materials, barrier)" % k)

    return PipelineConfig(patient=raw["patient"], data_dir=data_dir, output_dir=output_dir, steps=steps,
                          source=path, run_name=run_name, inflated=inflated, collapsed=collapsed,
                          structures=structures, setup_dir=fem_setup.workdir,
                          run_dir=output_dir / "runs" / run_name, check_inputs=check, geometry=geometry,
                          hilum=hilum, fem_setup=fem_setup, physics=physics, solver=solver,
                          collapse=_section(CollapseConfig, raw.get("collapse", {}), "collapse"),
                          fit=_section(FitConfig, raw.get("fit", {}), "fit"), ct=ct, contralateral=contralateral,
                          inside=inside, centrelines=centrelines,
                          raw=dict(raw, data_dir=str(data_dir), output_dir=str(output_dir)))
