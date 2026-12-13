"""Structures inside the lung parenchyma (config.STRUCTURES: the tumour, airways, arteries, veins): the one
place where a run learns which structure is given, with which material, and what to do with it.

A structure is a closed surface exported from its segment, inputs.<name>, in the inflated lung, with a
material, physics.materials.<name>:
  "parenchyma" (default)  passive: the mechanics is the lung's, the mesh unchanged (model fast, as validated)
  {name, E_Pa | E_ratio, nu, params} a material of its own: the mesh refined around the structure and its tetrahedra
                          tagged (fem_setup, structure_grid.py), the torch core gives them that material
                          (model accurate: some given structure has a material of its own)
                          With fem_setup.structures.representation "fraction": no refinement, each tetrahedron
                          of the mesh without the structures stiffer by its share of structure volume
                          (structure_grid.fraction_scale)
Either way the structure is carried by the FEM displacement and written with each run (tumour.py): a compact
one (config.COMPACT: the tumour) with its centroid, depth and path, a tree with its surface and displacement.

The steps call only these, so that setup, forward, fit, results and sequence do not know the structures:
    mesh(fs, lung)                                        fem_setup: the grid and the element size limits
    tag(grid, fs, nodes, tets)                            fem_setup: the label of each tetrahedron, summary entry
    setup_mismatch(cfg)                                   a setup made for other structures (None: it fits)
    solver_materials(cfg)                                 config.solver_options: {label: material, E ratio, nu}
    solver_fraction(cfg)                                  config.solver_options: the structures as volume fraction
    check_problem(cfg, problem)                           before solving: the mesh has the structures' tetrahedra
    load(cfg, problem)                                    before solving: read and check (fails early)
    write_state(cfg, problem, state, out)                 a run's result: files, summary entries
    write_frames(cfg, problem, out, lams, seq, U_final)   a collapse sequence: files per frame
"""

import json
import logging
import os

import numpy as np

from ..config import COMPACT, PARENCHYMA, STRUCTURES
from . import tumour

log = logging.getLogger(__name__)


def label_of(name):
    """The tetrahedron label of a structure (problem.npz tet_label; 0 = parenchyma)."""
    return STRUCTURES.index(name) + 1


# ------------------------------------------------------------------------------------------------
# fem_setup: the mesh of the structures with a material of their own (fs = cfg.fem_setup)
# ------------------------------------------------------------------------------------------------
def _surface(path):
    """(points, triangles) of a structure (LPS). Rasterised, so a few open or non-manifold edges (segment
    exports of thin branches) are only reported."""
    from ..data_io import read_surface
    from .geometry import face_adjacency, faces_of
    s = read_surface(path, space="LPS")
    P, tris = np.asarray(s.points, float), faces_of(s)
    bad = face_adjacency(tris)[1]
    if bad:
        log.warning("%s: %d open or non-manifold edges (rasterised anyway)", path.name, bad)
    return P, tris


def _file_id(path):
    """What identifies a structure's file for its mesh: path, size, modification time (None, None when the
    file cannot be read here: the reader reports it)."""
    try:
        st = os.stat(path)
    except OSError:
        return [str(path), None, None]
    return [str(path), int(st.st_size), int(st.st_mtime_ns)]


def mesh_settings(fs):
    """fem_setup.structures: the settings the mesh of the structures depends on."""
    return dict(voxel_mm=fs.structures_voxel_mm, size_factor=fs.structures_size_factor, min_mm=fs.structures_min_mm,
                max_mm=fs.structures_max_mm, min_radius_mm=fs.structures_min_radius_mm,
                compact_elements=fs.structures_compact_elements, grading=fs.structures_grading)


def mesh(fs, lung):
    """(grid, local_h): the structures of fs.structures on a voxel grid over the lung (points, outward
    triangles) and Netgen's element size limits along them; (None, None) without any."""
    if not fs.structures:
        return None, None
    from .structure_grid import StructureGrid
    grid = StructureGrid(lung, {k: _surface(p) for k, p in fs.structures.items()},
                         fs.structures_voxel_mm, fs.structures_min_radius_mm)
    local_h = grid.local_h(fs.structures_size_factor, fs.structures_min_mm, fs.structures_max_mm,
                           fs.structures_compact_elements)
    log.info("structures %s: element size %.1f-%.1f mm near them (%.1f x radius) at %d points, grading %.2f",
             ", ".join(fs.structures), fs.structures_min_mm, fs.structures_max_mm, fs.structures_size_factor,
             len(local_h), fs.structures_grading)
    return grid, local_h


def tag(grid, fs, nodes, tets):
    """(tet_label, summary entries): the structure of each tetrahedron, and per structure its file, label,
    tetrahedra, volume, plus the mesh settings."""
    if grid is None:
        return np.zeros(0, dtype=np.int8), None, None
    lab = grid.tet_labels(nodes, tets)
    a, b, c, d = (nodes[tets[:, k]] for k in range(4))
    vol = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6.0
    info = {}
    for name, path in fs.structures.items():
        k = label_of(name)
        info[name] = dict(source=str(path), file=_file_id(path), label=k, tets=int((lab == k).sum()),
                          volume_mL=float(vol[lab == k].sum() / 1000.0), voxel_volume_mL=grid.volume_mL.get(name))
    log.info("structures in the mesh: %s", ", ".join("%s %d tets (%.1f mL; voxels %.1f mL)" % (
        n, v["tets"], v["volume_mL"], v["voxel_volume_mL"]) for n, v in info.items()))
    return lab, info, mesh_settings(fs)


def setup_mismatch(cfg):
    """Why the existing setup (cfg.setup_dir) was not made for the structures with a material of their own
    of cfg (other structures, files, or mesh settings), or None when it was (or there is none to check)."""
    own = cfg.fem_setup.structures or {}
    if not own:
        return None
    f = cfg.setup_dir / "setup_summary.json"
    if not f.is_file():
        return "no setup_summary.json"
    s = json.loads(f.read_text())
    have = s.get("structures") or {}
    if set(have) != set(own):
        return "made for %s, now %s" % (", ".join(sorted(have)) or "none", ", ".join(sorted(own)))
    for name, path in own.items():
        if have[name].get("file") != _file_id(path):
            return "%s: another file (%s)" % (name, path)
    want = mesh_settings(cfg.fem_setup)
    if {k: v for k, v in (s.get("structures_mesh") or {}).items() if k in want} != want:
        return "other fem_setup.structures settings"
    return None


# ------------------------------------------------------------------------------------------------
# solving
# ------------------------------------------------------------------------------------------------
def solver_materials(cfg):
    """The cores' option structure_materials: {label: {material, material_params, E_ratio, nu}} of the given
    structures with a material of their own. The cores work with E = 1 (q = p / E): a structure's stiffness
    is its E over the parenchyma's: E_ratio as given, or E_Pa over the parenchyma's E (then E is fixed)."""
    E = cfg.physics.E_Pa
    out = {}
    for name, m in cfg.own_materials.items():
        ratio = m["E_ratio"] if "E_ratio" in m else m["E_Pa"] / E.value
        out[label_of(name)] = dict(material=m["name"], material_params=m["params"], E_ratio=ratio,
                                   nu=m["nu"])
    return out


def solver_fraction(cfg):
    """The torch core's option structure_fraction: {"voxel_mm", "structures": {name: {"file", "E_ratio"}}} of
    the structures with a material of their own (representation "fraction"; structure_grid.fraction_scale):
    E_ratio as given, or E_Pa over the parenchyma's E (then E is fixed)."""
    E = cfg.physics.E_Pa
    return dict(voxel_mm=float(cfg.fem_setup.structures_voxel_mm),
                structures={name: dict(file=str(cfg.inside[name]),
                                       E_ratio=float(m["E_ratio"] if "E_ratio" in m else m["E_Pa"] / E.value))
                            for name, m in cfg.own_materials.items()})


def check_problem(cfg, problem):
    """The mesh has tetrahedra for each structure with a material of its own (else fem_setup must be run);
    as volume fraction they need none (the core rasterises them on the mesh without them)."""
    own = cfg.own_materials
    if not own or cfg.representation == "fraction":
        return
    lab = np.asarray(problem.tet_label)
    if len(lab) != len(problem.tets):
        raise ValueError("%s: no structure labels in %s/problem.npz: run fem_setup with the structures"
                         % (", ".join(own), cfg.setup_dir))
    empty = [n for n in own if not np.any(lab == label_of(n))]
    if empty:
        raise ValueError("%s: no tetrahedra in %s/problem.npz (a setup made for other structures, or the structure "
                         "outside the lung): run fem_setup" % (", ".join(empty), cfg.setup_dir))


_loaded = {}                          # the trackers of the last (problem, structures): read once per run


def load(cfg, problem):
    """{structure: tracker} of the structures given in the inputs (empty without any). The same problem and
    files give the same trackers (forward, results and sequence call this in turn)."""
    check_problem(cfg, problem)
    import hashlib
    mesh = hashlib.sha1(np.ascontiguousarray(problem.nodes).tobytes() + np.ascontiguousarray(problem.tets).tobytes())
    key = (mesh.hexdigest(), tuple((n, tuple(_file_id(p))) for n, p in sorted(cfg.inside.items())))
    if _loaded.get("key") != key:
        _loaded.clear()
        _loaded.update(key=key, trackers={
            name: tumour.load(path, problem, name, compact=name in COMPACT) for name, path in cfg.inside.items()})
    return _loaded["trackers"]


# ------------------------------------------------------------------------------------------------
# outputs
# ------------------------------------------------------------------------------------------------
def write_state(cfg, problem, state, out):
    """Each structure in the run's state: its files in `out` and its summary entry (dict)."""
    res = {}
    lab = np.asarray(problem.tet_label)
    for name, trk in load(cfg, problem).items():
        info = tumour.write_state(trk, problem, state, out, cfg.solver.core)
        if info is None:
            continue
        m = cfg.physics.materials[name]
        if isinstance(m, dict) and "E_ratio" in m and (state.get("physics") or {}).get("E_Pa") is not None:
            m = dict(m, E_Pa=m["E_ratio"] * state["physics"]["E_Pa"])     # at the run's E
        res[name] = dict(info, source=str(cfg.inside[name]), material=m)
        if m != PARENCHYMA and cfg.representation == "conforming" and len(lab) == len(problem.tets):
            res[name]["tets"] = int((lab == label_of(name)).sum())
    return res


def write_frames(cfg, problem, out, lams, seq, U_final):
    """Each structure in each frame of a sequence; adds what only the frames give (the distance travelled)
    to the run's summary."""
    summary_path = out.parent / "summary.json"
    for name, trk in load(cfg, problem).items():
        extra = tumour.write_frames(trk, problem, out, lams, seq, U_final)
        if extra and summary_path.is_file():
            s = json.loads(summary_path.read_text())
            if s.get(name):
                s[name].update(extra)
                summary_path.write_text(json.dumps(s, indent=2))
