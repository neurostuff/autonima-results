"""Cache one MapLibrary per gold studyset and per pipeline run, so refits need no NiMARE."""
import sys, warnings, logging, json
from pathlib import Path
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
sys.path.insert(0, str(Path(__file__).parent))
import fastmkda as f
ROOT = Path(__file__).resolve().parents[3]; NMB = ROOT.parent / "neurometabench/data/nimads"; W = Path(__file__).parent / "work"
jobs = sys.argv[1:]
for j in jobs:
    proj, run = j.split(":")
    src = NMB / proj / "merged/nimads_studyset.json" if run == "gold" else ROOT / f"projects/{proj}/{run}/outputs/nimads_studyset.json"
    out = W / (f"gold_{proj}.npz" if run == "gold" else f"run_{proj}__{run}.npz")
    if out.exists() or not src.exists():
        print("skip", j, src.exists()); continue
    ss = f.load_json(src); ids = None
    if run != "gold":
        an = f.load_json(src.parent / "nimads_annotation.json"); an = an[0] if isinstance(an, list) else an
        ids = sorted({n["analysis"] for n in an["notes"]})
    lib = f.MapLibrary.build(ss, out, ids=ids); print(j, len(lib.ids), flush=True)
