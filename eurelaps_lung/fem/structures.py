"""Structures inside the lung parenchyma (config.STRUCTURES: the tumour so far).

A structure is a closed surface exported from its segment, inputs.<name>, with a material,
physics.materials.<name>. With the parenchyma's material (the only one so far) it is passive: the
mechanics is the lung's, unchanged, and the structure is carried by the FEM displacement (tumour.py).
A material of its own will need the structure's elements in the mesh (fem_setup) and a material per
element in the cores: config._materials refuses it until then, and this module is where the runs will
learn which structure has which material.

The runs call only these, so that forward, fit and sequence do not know the structures:
    load(cfg, problem)                                    before solving: read and check (fails early)
    write_state(cfg, problem, state, out)                 a run's result: files, summary entries
    write_frames(cfg, problem, out, lams, seq, U_final)   a collapse sequence: files per frame
"""

import json
import logging

from ..config import PARENCHYMA, STRUCTURES
from . import tumour

log = logging.getLogger(__name__)


def load(cfg, problem):
    """{structure: tracker} of the structures given in the inputs (empty without any)."""
    out = {}
    for name in STRUCTURES:
        path = getattr(cfg, name, None)
        if path is None:
            continue
        material = cfg.physics.materials.get(name, PARENCHYMA)
        if material != PARENCHYMA:                              # config._materials refuses it already
            raise NotImplementedError("physics.materials.%s: %s" % (name, material))
        out[name] = tumour.load(path, problem, name)
    return out


def write_state(cfg, problem, state, out):
    """Each structure in the run's state: its files in `out` and its summary entry (dict)."""
    res = {}
    for name, trk in load(cfg, problem).items():
        info = tumour.write_state(trk, problem, state, out, cfg.solver.core)
        if info is not None:
            res[name] = dict(info, source=str(getattr(cfg, name)), material=cfg.physics.materials[name])
    return res


def write_frames(cfg, problem, out, lams, seq, U_final):
    """Each structure in each frame of a sequence; adds what only the frames give (the distance travelled)
    to the run's summary."""
    for name, trk in load(cfg, problem).items():
        extra = tumour.write_frames(trk, problem, out, lams, seq, U_final)
        summary_path = out.parent / "summary.json"
        if extra and summary_path.is_file():
            s = json.loads(summary_path.read_text())
            if s.get(name):
                s[name].update(extra)
                summary_path.write_text(json.dumps(s, indent=2))
