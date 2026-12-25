"""Compare fastmkda with the lab's own fit on expert studysets. Prints max |dz| and r."""
import sys, time, warnings, logging
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT / "scripts")]
import fastmkda as f, mkda_fit
from map_mask import brain_mask
NMB = ROOT.parent / "neurometabench/data/nimads"
work = Path(__file__).parent / "work"
for proj, col in [("vbm_of_ptsd", "nonptsdgtptsd_merged"), ("emotion_regulation_2022", "increase"), ("decision_making", "perceptual_dm_july2019")]:
    ss = f.load_json(NMB / proj / "merged/nimads_studyset.json"); an = f.load_json(NMB / proj / "merged/nimads_annotation.json")
    ids = f.load_annotation_ids(an, col)
    t = time.time(); lib = f.MapLibrary.build(ss, work / f"gold_{proj}.npz"); t1 = time.time()
    fit = lib.fit(ids); t2 = time.time()
    z, zc, n = mkda_fit.fit(ss, ids); t3 = time.time()
    m = brain_mask()
    print(proj, col, "n", fit.n, n, "| raw max|dz| %.2e r %.6f" % (np.abs(fit.z - z[m]).max(), np.corrcoef(fit.z, z[m])[0, 1]),
          "| fdr max|dz| %.2e dice %s" % (np.abs(fit.z_fdr - np.clip(zc[m], 0, None)).max(), f.dice(fit.z_fdr, zc[m])),
          "| build %.1fs fast %.3fs nimare %.1fs" % (t1 - t, t2 - t1, t3 - t2), flush=True)
