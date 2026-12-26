"""Joins the per-target simulation files, and applies the rules of PREDICTION.md to the finished tables."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[1]; s = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "work/sim").glob("*.csv"))]); s["events"] = (s.fwer * s.sims).round().astype(int)
ci = [binomtest(int(k), int(n)).proportion_ci(method="wilson") for k, n in zip(s.events, s.sims)]; s["fwer_lo"], s["fwer_hi"] = [c.low for c in ci], [c.high for c in ci]; s.to_csv(ROOT / "tables/simulated_error.csv", index=False)
g = s.groupby("scenario", sort=False).agg(targets=("fwer", "size"), median=("fwer", "median"), low=("fwer", "min"), high=("fwer", "max"), pooled=("events", "sum"), n=("sims", "sum")); g["pooled"] = g.pooled / g.n; print(g.round(4).to_string())
x = s.pivot_table(index=["project", "target"], columns="scenario", values="fwer"); print(x.round(3).to_string())
r = pd.read_csv(ROOT / "tables/refit_cross_paper.csv"); res = {}
for b, q in r.groupby("bound"):
    n = int((q.p_r2 <= .05).sum()); by = q.groupby("project").p_r2.apply(lambda v: (v <= .05).any()); res[b] = dict(targets=len(q), below_null_5pct=n, binom_p=float(binomtest(n, len(q), .05, alternative="greater").pvalue), reviews=len(by), reviews_with_one=int(by.sum()), r2_median=q.r2.median(), r2_min=q.r2.min(), dice_median=q.dice.median(), dice_min=q.dice.min(), sig_change_median=float((q.sig_after / q.sig_before - 1).median()), null_sig_change_median=float((q.null_sig_median / q.sig_before - 1).median()), clusters_lost=int(q.clusters_lost.sum()), clusters_before=int(q.clusters_before.sum()), samelab_targets=int(q.p_r2_samelab.notna().sum()), samelab_below=int((q.p_r2_samelab <= .05).sum()))
w = pd.read_csv(ROOT / "tables/refit_within_paper.csv"); w = w[w.k_analyses > w.k_papers]; res["within_paper"] = dict(targets=len(w), r2_median=w.r2_paper.median(), r2_min=w.r2_paper.min(), dice_median=w.dice_paper.median(), dice_min=w.dice_paper.min(), sig_change_median=float((w.sig_paper / w.sig_vox - 1).median()), null_sig_change_median=float((w.null_sig_med / w.sig_vox - 1).median()), below_null_5pct=int((w.p_r2 <= .05).sum()), clusters_lost=int(w.clusters_lost_paper.sum()), clusters_before=int(w.clusters_before_paper.sum()))
(ROOT / "tables/decision_numbers.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
v = pd.read_csv(ROOT / "work/pairs/adjudicated_pairs.csv", dtype=str); v["confidence"] = v.confidence.where(v.verdict.isin(["same", "partial"]), "-")
v.groupby(["project", "role", "verdict", "confidence"]).size().rename("pairs").reset_index().to_csv(ROOT / "tables/pair_verdict_counts.csv", index=False)  # counts only; the pairs themselves stay in work/pairs
k = pd.read_csv(ROOT / "work/pairs/coordinate_matches.csv", dtype=str); print("pairs of contrasts with near-identical foci, different entries:", (k.same_study == "False").sum())
