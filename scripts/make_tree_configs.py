"""Cohort configs with the trees: <out>/<p>.json = configs/<p>.json + the airway, artery and vein trees with a
material of their own (E_ratio), in the representation asked, output in <root>/{HD,CZ}_dataset/<output>_{HD,CZ}/<p>
(the vessel campaign's folders), so that main_fit.py / main_calibrate.py run the model with the trees from config
files alone (server paths by default).

  conforming   the trees' surfaces (<trees>/<p>/<tree>_inflated.vtk), the mesh refined around them
               (fem/setup_conforming_airways-arteries-veins/)
  embedded     the same surfaces (tracked) + their centrelines (<trees>/<p>/<tree>_centerline_inflated.vtk) as
               axial 1D elements on the fast mesh (fem/setup/ of the output folder)

  python scripts/make_tree_configs.py --ratio 100 --out configs_vessels_r100
  python scripts/make_tree_configs.py --ratio 100 --representation embedded --out configs_embedded_r100
  python scripts/make_tree_configs.py --airways 50 --vessels 10 --require-run fitE_vessels --out configs_vessels
"""

import argparse
import json
from pathlib import Path

TREES = ("airways", "arteries", "veins")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ratio", type=float, help="the same E ratio for the three trees")
    ap.add_argument("--airways", type=float, default=50.0, help="without --ratio (default 50)")
    ap.add_argument("--vessels", type=float, default=10.0, help="arteries and veins, without --ratio (default 10)")
    ap.add_argument("--representation", choices=("conforming", "embedded"), default="conforming")
    ap.add_argument("--segment-mm", type=float, help="embedded: segment length (default: the config default, 2 mm)")
    ap.add_argument("--configs", default="configs", help="folder of the cohort configs (default configs)")
    ap.add_argument("--root", default="/home/jovyan/Dataset_Lungs")
    ap.add_argument("--trees", default="trees_inflated_fitE_v4", help="folder of the trees in <root>/<D>_dataset")
    ap.add_argument("--output", default="FEM_v4_vessels", help="output folders <root>/<D>_dataset/<output>_<D>/<p>")
    ap.add_argument("--require-run", help="only the patients with this run in their output folder")
    ap.add_argument("--out", required=True, help="folder of the new configs")
    a = ap.parse_args(argv)
    ratio = {t: a.ratio for t in TREES} if a.ratio else {"airways": a.airways, "arteries": a.vessels, "veins": a.vessels}

    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.configs).glob("*.json")):
        raw = json.loads(f.read_text())
        p = raw["patient"]
        D = "HD" if p.startswith("karl") else "CZ"
        R = Path(a.root) / ("%s_dataset" % D)
        out = R / ("%s_%s" % (a.output, D)) / p
        if a.require_run and not (out / "runs" / a.require_run / "summary.json").is_file():
            print("%s: no %s run, skipped" % (p, a.require_run))
            continue
        raw["data_dir"] = str((f.parent / raw["data_dir"]).resolve())
        raw["output_dir"] = str(out)
        mats = raw.setdefault("physics", {}).setdefault("materials", {})
        cl, missing = {}, []
        for t in TREES:
            surf = R / a.trees / p / ("%s_inflated.vtk" % t)
            line = R / a.trees / p / ("%s_centerline_inflated.vtk" % t)
            if not surf.is_file() or (a.representation == "embedded" and not line.is_file()):
                missing.append(t)
                continue
            raw["inputs"][t] = str(surf)
            mats[t] = {"name": "neo_hookean", "E_ratio": ratio[t], "nu": 0.45}
            cl[t] = str(line)
        if not cl:
            print("%s: no trees in %s, skipped" % (p, R / a.trees / p))
            continue
        st = raw.setdefault("fem_setup", {}).setdefault("structures", {})
        st["representation"] = a.representation
        if a.representation == "embedded":
            raw["inputs"]["centrelines"] = cl
            if a.segment_mm:
                st["segment_mm"] = a.segment_mm
        raw.setdefault("fit", {})["level_min_improve"] = 0.001    # as the vessel fits of 2026-12-11/12
        (dst / f.name).write_text(json.dumps(raw, indent=2))
        note = ""
        if a.representation == "embedded" and not (out / "fem" / "setup" / "problem.npz").is_file():
            note = "  (no fem/setup/problem.npz in %s: copy the fast setup of FEM_v4 there, or run fem_setup)" % out
        print("%s: %s %s%s%s" % (p, a.representation, ", ".join("%s x%g" % (t, ratio[t]) for t in cl),
                                 "; missing " + ", ".join(missing) if missing else "", note))


if __name__ == "__main__":
    main()
