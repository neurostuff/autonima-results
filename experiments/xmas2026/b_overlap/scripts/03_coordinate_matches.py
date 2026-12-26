"""Pairs of studies in one review with near-identical foci. Needs no text. Compares every analysis pair in three frames:
as stored, and after Talairach->MNI conversion of either side, so a copied list survives a space change."""
import json, itertools, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from nimare.utils import tal2mni
ROOT = Path(__file__).resolve().parents[1]; NMB = Path("/home/user/neurometabench/data/nimads"); out = []
TOL = 1.5  # mm per axis
for d in sorted(NMB.iterdir()):
    ss = json.loads((d / "merged/nimads_studyset.json").read_text()); A = []
    for s in ss["studies"]:
        for a in s["analyses"]:
            P = [p for p in a["points"] if len(p.get("coordinates") or []) == 3]
            if len(P) < 3: continue
            x = np.array([p["coordinates"] for p in P], float); tal = np.array([(p.get("space") or "MNI").upper().startswith("TAL") for p in P])
            m = x.copy()
            if tal.any(): m[tal] = tal2mni(x[tal])
            A.append((s["id"], a["id"], a["name"], x, m, tal2mni(x)))
    for i, j in itertools.combinations(range(len(A)), 2):
        a, b = A[i], A[j]; best = 0
        for fa, fb in ((3, 3), (4, 4), (5, 3), (3, 5)):
            t = cKDTree(b[fb]); dist, k = t.query(a[fa], p=np.inf, distance_upper_bound=TOL)
            best = max(best, len({q for q, z in zip(k, dist) if np.isfinite(z)}))
        n = min(len(a[3]), len(b[3]))
        if best >= 3 and best / n >= .25:
            out.append(dict(project=d.name, study_a=a[0], study_b=b[0], same_study=a[0] == b[0], analysis_a=a[1], analysis_b=b[1], name_a=a[2][:80], name_b=b[2][:80], n_a=len(a[3]), n_b=len(b[3]), matched=best, share_smaller=round(best / n, 3)))
o = pd.DataFrame(out).sort_values(["same_study", "share_smaller"], ascending=[True, False]); o.to_csv(ROOT / "work/pairs/coordinate_matches.csv", index=False)
print(o.groupby(["project", "same_study"]).size()); print(o[~o.same_study].drop(columns=["same_study"]).to_string())
