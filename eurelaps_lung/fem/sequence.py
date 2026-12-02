"""Collapse sequence of a run, to look at in 3D Slicer (or ParaView): the state of
output_dir/runs/<run_name>/ re-solved with its load ramped 0 -> 100 %% (quasi-static load path,
each frame warm-started from the previous one, same core and options), or, mode "linear", a
straight morph from the inflated to the final shape (no FEM library needed).

Output, output_dir/runs/<run_name>/sequence/ (self-contained: copy the folder to the machine with Slicer):
  frame_000.vtp ...           surface per frame: Displacement_mm, Disp_mag_mm, Pressure_Pa
                              (+ Error_mm with a collapsed lung, WallDistance_mm with a wall)
  volume_000.vtk ...          volume frames (volume=True)
  collapse.pvd                ParaView: open, Apply, Play (time = load fraction)
  target.vtp, hilum_anchor.mrk.json
  tumour_000.vtp ...          with inputs.tumour: the tumour per frame (fem/tumour.py), its centroid path
  tumour_path.vtp,            (polyline) and per frame the centroid, its displacement, depth below the
  tumour_track.csv            pleura, closest pleura point (LPS mm) and the collapse % of the lung
  load_collapse_in_slicer.py  then, on the Slicer machine, one command:
                                  Slicer --python-script <folder>/load_collapse_in_slicer.py
                              (or in Slicer's Python console: p = r'<that file>'; exec(open(p).read(), {'__file__': p}))
                              loads everything, colours by displacement and starts playing
"""

import json
import logging
import shutil
import time

import numpy as np

from ..data_io import write_surface
from .geometry import WallDistance, polydata
from .problem import CollapseProblem
from . import tumour

log = logging.getLogger(__name__)


def make_sequence(cfg, frames=30, mode="fem", volume=False, fps=8.0, solver=None):
    """solver: a core already built on this problem (the forward step passes its own)."""
    problem = CollapseProblem.load(cfg.setup_dir / "problem.npz")
    state_path = cfg.run_dir / "state.npz"
    if not state_path.is_file():
        raise SystemExit("%s not found: run the collapse or fit step of this config first" % state_path)
    with np.load(state_path) as b:
        q, nu, labels, Us_best = b["q"], float(b["nu"]), b["tri_labels"], b["surface_displacement"]
        body, body_dir, sign = float(b["body"]), b["body_direction"], float(b["pressure_sign"])
        U_final = b["solver_state"] if "solver_state" in b.files else None
    E = json.loads((cfg.run_dir / "summary.json").read_text())["physics"]["E_Pa"]
    X_ref, tris = problem.reference, problem.tris
    target_surf = WallDistance(*problem.target_surface) if problem.has_target else None
    out = cfg.run_dir / "sequence"
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("frame_*.vtp")) + list(out.glob("volume_*.vtk")) + list(out.glob("tumour_*")):
        old.unlink()
    lams = np.linspace(0.0, 1.0, frames + 1)
    log.info("%s: %d frames, mode %s, nu=%.3f, mean p=%.0f Pa", cfg.patient, len(lams), mode, nu, q.mean() * E)

    # displacement per frame
    seq, n_lin, t0 = [], 0, time.time()
    if mode == "fem":
        if solver is None:
            from .fit import make_solver
            solver = make_solver(cfg, problem)
        solver.reset()
        solver.set_regions(labels, len(q))
        if body:
            solver.set_body(body_dir)
    else:
        solver = None
    for i, lam in enumerate(lams):
        Us, state = Us_best * lam, None
        if solver is not None and lam > 0.0:
            r = solver.solve(sign * q * lam, nu, body * lam) if body else solver.solve(sign * q * lam, nu)
            if r is None:
                n_lin += 1
                log.warning("frame %d (%.0f%%): Newton failed, linear morph used for this frame", i, 100 * lam)
            else:
                Us, state = r, solver.get_state()
        seq.append((Us, state))
        if i % 5 == 0 or i == len(lams) - 1:
            log.info("frame %3d/%d  load %5.1f%%  (%.0f s)", i, len(lams) - 1, 100 * lam, time.time() - t0)
    d_end = np.linalg.norm(seq[-1][0] - Us_best, axis=1)
    log.info("last frame vs the run's solution: mean %.2e, max %.2e mm", d_end.mean(), d_end.max())
    if d_end.max() > 1e-3:
        log.warning("the load ramp reached a different equilibrium; the last frame is replaced by the run's solution")
        seq[-1] = (Us_best, None)

    # write
    wall = WallDistance(problem.wall_points, problem.wall_tris) if problem.has_wall else None
    q_tri = np.where(labels >= 0, q[np.maximum(labels, 0)], 0.0) * E
    dmax = max(np.linalg.norm(Us, axis=1).max() for Us, _ in seq)
    names = []
    for i, (lam, (Us, state)) in enumerate(zip(lams, seq)):
        s = polydata(X_ref + Us, tris)
        s.point_data["Displacement_mm"] = Us
        s.point_data["Disp_mag_mm"] = np.linalg.norm(Us, axis=1)
        if target_surf is not None:
            s.point_data["Error_mm"] = np.linalg.norm(X_ref + Us - target_surf.closest(X_ref + Us)[0], axis=1)
        if wall is not None:
            s.point_data["WallDistance_mm"] = wall.distance(X_ref + Us)   # > 0 outside the cavity
        s.cell_data["Pressure_Pa"] = q_tri * lam
        s.field_data["LoadFraction"] = np.array([lam])
        names.append("frame_%03d.vtp" % i)
        write_surface(s, out / names[-1], "LPS")
        if volume and solver is not None and state is not None:
            try:
                solver.export_volume(out / ("volume_%03d.vtk" % i), state)
            except NotImplementedError:
                pass

    trk = tumour.load(cfg, problem)
    if trk is not None:
        _tumour_frames(trk, problem, out, lams, seq, U_final)

    with open(out / "collapse.pvd", "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n <Collection>\n')
        for lam, n in zip(lams, names):
            f.write('  <DataSet timestep="%.4f" group="" part="0" file="%s"/>\n' % (lam, n))
        f.write(" </Collection>\n</VTKFile>\n")
    if problem.has_target:
        write_surface(polydata(*problem.target_surface), out / "target.vtp", "LPS")
    if cfg.hilum.output.is_file():
        shutil.copy(cfg.hilum.output, out / "hilum_anchor.mrk.json")
    script = out / "load_collapse_in_slicer.py"
    script.write_text(SLICER_SCRIPT % dict(folder=str(out), n=len(names), dmax=float(np.ceil(dmax)), fps=fps))

    vols = [abs(polydata(X_ref + seq[j][0], tris).volume) / 1000 for j in (0, len(seq) // 2, -1)]
    log.info("volume: start %.0f mL -> half load %.0f mL -> end %.0f mL; %d frame(s) by linear morph", *vols, n_lin)
    log.info("sequence written to %s. Slicer: Slicer --python-script %s (or in the Python console: "
             "p = r'%s'; exec(open(p).read(), {'__file__': p})); ParaView: open %s, Apply, Play",
             out, script, script, out / "collapse.pvd")
    return out


def _tumour_frames(trk, problem, out, lams, seq, U_final):
    """tumour_###.vtp, tumour_path.vtp and tumour_track.csv: the tumour in each frame. A frame without its
    own solver state (linear morph, or the run's solution put back as the last frame) uses the run's
    nodal displacement scaled by the load fraction (the exact one for the last frame)."""
    from ..data_io import write_surface
    from .geometry import polydata, signed_volume
    U_final = tumour.nodal_displacement(problem, U_final)
    X_ref, tris = problem.reference, problem.tris
    V0 = signed_volume(X_ref, tris)
    rows, path, travelled = [], [], 0.0
    for i, (lam, (Us, state)) in enumerate(zip(lams, seq)):
        U = tumour.nodal_displacement(problem, state)
        if U is None:
            if U_final is None:
                log.warning("tumour: no nodal displacement for frame %d (core without it): not tracked", i)
                return
            U = U_final * lam
        pts, m = trk.measure(U, Us)
        vol = 100.0 * signed_volume(X_ref + Us, tris) / V0
        write_surface(tumour.surface(trk, pts, dict(LoadFraction=lam, Centroid_LPS=m["centroid_mm"])),
                      out / ("tumour_%03d.vtp" % i), "LPS")
        if path:
            travelled += float(np.linalg.norm(np.subtract(m["centroid_mm"], path[-1])))
        path.append(m["centroid_mm"])
        rows.append([i, 100.0 * lam, vol, 100.0 - vol, *m["centroid_mm"], *m["displacement_mm"],
                     m["displacement_norm_mm"], m["depth_mm"], m["edge_to_pleura_mm"], *m["closest_pleura_mm"],
                     travelled, m["volume_mL"], m["volume_change_percent"]])
    P = np.asarray(path)
    write_surface(polydata_lines(P), out / "tumour_path.vtp", "LPS")
    with open(out / "tumour_track.csv", "w") as f:
        f.write(",".join(tumour.TRACK_COLUMNS) + "\n")
        for r in rows:
            f.write("%d," % r[0] + ",".join("%.3f" % v for v in r[1:]) + "\n")
    log.info("tumour: centroid travelled %.1f mm (%.1f mm from start to end), depth below the pleura %.1f -> "
             "%.1f mm, volume %+.1f %%; tumour_track.csv written", travelled, rows[-1][10], rows[0][11], rows[-1][11],
             rows[-1][18])
    summary_path = out.parent / "summary.json"                 # the path length is known only from the frames
    if summary_path.is_file():
        s = json.loads(summary_path.read_text())
        if s.get("tumour"):
            s["tumour"]["path_length_mm"] = travelled
            s["tumour"]["frames"] = len(rows)
            summary_path.write_text(json.dumps(s, indent=2))


def polydata_lines(P):
    """A polyline through the points P (n, 3)."""
    from .. import vtk_mesh as vm
    return vm.Surface(np.asarray(P, float), lines=np.c_[np.arange(len(P) - 1), np.arange(1, len(P))])


SLICER_SCRIPT = r'''"""Lung collapse sequence for 3D Slicer, written by eurelaps_lung.

    Slicer --python-script load_collapse_in_slicer.py
or, in Slicer's Python console:
    p = r'<this folder>/load_collapse_in_slicer.py'; exec(open(p).read(), {'__file__': p})
(plain exec(open(...).read()) does not tell the script where it is)

Loads the frames as a sequence (coloured by displacement), the target as a grey wireframe
("LungCollapse_target"), the hilum spheres and, when there is one, the tumour (green, its centroid as a
yellow point and its path as a green line, played with the lung), switches to the 3D view and starts playing. Files are looked up next to this
script, so the folder can be copied anywhere.
"""
import os
import sys

import slicer

FALLBACK = %(folder)r
N_FRAMES = %(n)d
DISP_MAX_MM = %(dmax).1f
FPS = %(fps)g


def _folder():
    for p in (globals().get("__file__"), sys.argv[0] if sys.argv and sys.argv[0].endswith(".py") else None):
        if p and os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(p)), "frame_000.vtp")):
            return os.path.dirname(os.path.abspath(p))
    if os.path.isfile(os.path.join(FALLBACK, "frame_000.vtp")):
        return FALLBACK
    raise RuntimeError("frames not found next to the script nor in %%s; in the Python console run it as "
                       "p = r'<path>/load_collapse_in_slicer.py'; exec(open(p).read(), {'__file__': p})" %% FALLBACK)


def _load_tumour(folder, browser):
    """The tumour frames and its centroid (tumour_track.csv) as sequences in the same browser."""
    if not os.path.isfile(os.path.join(folder, "tumour_000.vtp")):
        return []
    tseq = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSequenceNode", "LungCollapse_tumour_seq")
    tseq.SetIndexName("load")
    tseq.SetIndexUnit("%%")
    cseq = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSequenceNode", "LungCollapse_tumour_centroid_seq")
    cseq.SetIndexName("load")
    cseq.SetIndexUnit("%%")
    rows = []
    track = os.path.join(folder, "tumour_track.csv")
    if os.path.isfile(track):
        with open(track) as f:
            head = f.readline().strip().split(",")
            rows = [dict(zip(head, map(float, line.split(",")))) for line in f if line.strip()]
    for i in range(N_FRAMES):
        key = "%%.1f" %% (100.0 * i / max(N_FRAMES - 1, 1))
        node = slicer.util.loadModel(os.path.join(folder, "tumour_%%03d.vtp" %% i))
        tseq.SetDataNodeAtValue(node, key)
        slicer.mrmlScene.RemoveNode(node)
        if i < len(rows):
            r = rows[i]
            m = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode")
            m.AddControlPoint([-r["centroid_L"], -r["centroid_P"], r["centroid_S"]])   # LPS -> RAS
            m.SetNthControlPointLabel(0, "tumour %%.0f mm" %% r["disp_mm"])
            cseq.SetDataNodeAtValue(m, key)
            slicer.mrmlScene.RemoveNode(m)
    browser.AddSynchronizedSequenceNode(tseq)
    out = [("LungCollapse_tumour", (0.1, 0.8, 0.2))]
    if cseq.GetNumberOfDataNodes():
        browser.AddSynchronizedSequenceNode(cseq)
        out.append(("LungCollapse_tumour_centroid", (1.0, 1.0, 0.0)))
    else:
        slicer.mrmlScene.RemoveNode(cseq)
    print("tumour: %%d frames%%s" %% (tseq.GetNumberOfDataNodes(), ", centroid and its path (green line)" if rows else ""))
    return out


def load_collapse():
    folder = _folder()
    scene = slicer.mrmlScene                                    # reload cleanly: only our own nodes
    for node in [scene.GetNthNode(i) for i in range(scene.GetNumberOfNodes())]:
        if node is not None and ((node.GetName() or "").startswith("LungCollapse")
                                 or node.GetAttribute("LungCollapse") == "1"):
            scene.RemoveNode(node)

    seq = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSequenceNode", "LungCollapse_seq")
    seq.SetIndexName("load")
    seq.SetIndexUnit("%%")
    for i in range(N_FRAMES):
        node = slicer.util.loadModel(os.path.join(folder, "frame_%%03d.vtp" %% i))   # SPACE=LPS in the file
        seq.SetDataNodeAtValue(node, "%%.1f" %% (100.0 * i / max(N_FRAMES - 1, 1)))
        slicer.mrmlScene.RemoveNode(node)

    browser = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSequenceBrowserNode", "LungCollapse_browser")
    browser.AddSynchronizedSequenceNode(seq)
    tumour_nodes = _load_tumour(folder, browser)
    browser.SetSelectedItemNumber(0)
    slicer.modules.sequences.logic().UpdateProxyNodesFromSequences(browser)
    proxy = browser.GetProxyNode(seq)
    proxy.SetName("LungCollapse")
    proxy.CreateDefaultDisplayNodes()
    d = proxy.GetDisplayNode()
    d.SetColor(0.9, 0.5, 0.4)
    try:                                                        # colour by displacement, fixed range
        d.SetActiveScalarName("Disp_mag_mm")
        d.SetAndObserveColorNodeID("vtkMRMLColorTableNodeFileColdToHotRainbow.txt")
        d.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
        d.SetScalarRange(0.0, DISP_MAX_MM)
        d.SetScalarVisibility(True)
    except Exception as e:
        print("displacement colouring not set (%%s)" %% e)

    if os.path.isfile(os.path.join(folder, "target.vtp")):
        tgt = slicer.util.loadModel(os.path.join(folder, "target.vtp"))
        tgt.SetName("LungCollapse_target")
        tgt.GetDisplayNode().SetRepresentation(1)               # wireframe
        tgt.GetDisplayNode().SetColor(0.6, 0.6, 0.6)
    hil = os.path.join(folder, "hilum_anchor.mrk.json")
    if os.path.isfile(hil):
        before = set(n.GetID() for n in slicer.util.getNodesByClass("vtkMRMLMarkupsNode"))
        slicer.util.loadMarkups(hil)
        for n in slicer.util.getNodesByClass("vtkMRMLMarkupsNode"):
            if n.GetID() not in before:
                n.SetAttribute("LungCollapse", "1")

    for name, color in tumour_nodes:                            # proxies of the tumour sequences
        for i in range(browser.GetNumberOfSynchronizedSequenceNodes()):
            s = browser.GetNthSynchronizedSequenceNode(i)
            if s.GetName() == name + "_seq":
                pr = browser.GetProxyNode(s)
                pr.SetName(name)
                pr.CreateDefaultDisplayNodes()
                pr.GetDisplayNode().SetColor(*color)
                if pr.IsA("vtkMRMLModelNode"):
                    pr.GetDisplayNode().SetScalarVisibility(False)
                    pr.GetDisplayNode().SetOpacity(0.9)
                else:
                    pr.GetDisplayNode().SetSelectedColor(*color)
                    pr.GetDisplayNode().SetGlyphScale(3.0)
    if tumour_nodes:
        d.SetOpacity(0.35)                                      # see the tumour through the lung
        if os.path.isfile(os.path.join(folder, "tumour_path.vtp")):
            pth = slicer.util.loadModel(os.path.join(folder, "tumour_path.vtp"))
            pth.SetName("LungCollapse_tumour_path")
            pth.GetDisplayNode().SetColor(0.1, 0.7, 0.2)
            pth.GetDisplayNode().SetLineWidth(3)

    lm = slicer.app.layoutManager()
    lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView)
    lm.threeDWidget(0).threeDView().resetFocalPoint()
    slicer.modules.sequences.setToolBarActiveBrowserNode(browser)
    slicer.modules.sequences.showSequenceBrowser(browser)
    browser.SetPlaybackRateFps(FPS)
    browser.SetPlaybackLooped(True)
    browser.SetPlaybackActive(True)
    print("Loaded %%d frames from %%s: colour = displacement 0-%%.0f mm, grey wireframe = target. "
          "Pause / scrub with the Sequences toolbar." %% (seq.GetNumberOfDataNodes(), folder, DISP_MAX_MM))


load_collapse()
'''
