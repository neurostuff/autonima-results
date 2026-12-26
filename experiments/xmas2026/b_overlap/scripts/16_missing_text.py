"""How much overlap is hidden by missing full text? Exploratory: apply the rate seen when both papers were open to all candidate pairs with
the same number of shared authors and year gap (direct standardisation). Assumes open-access pairs are like the others, which is not tested."""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "work/pairs/adjudicated_pairs.csv", dtype=str); C = pd.read_csv(ROOT / "work/candidates_all.csv", dtype=str)[["project", "a", "b", "n_shared", "year_gap"]]; P = P.merge(C, on=["project", "a", "b"], suffixes=("", "_c")); t = P[P.role == "tier1"].copy()
t["lv"] = [{"confirmed": 3, "probable": 2, "weak": 1}[c] if v in ("same", "partial") else 0 for v, c in zip(t.verdict, t.confidence)]
t["st"] = np.minimum(t.n_shared_c.astype(int), 3).astype(str) + "_" + (t.year_gap.astype(int) <= 2).astype(str); t["ft"] = t.fulltexts.astype(int); rng = np.random.default_rng(0); out = {}
def est(d, thr):
    a = d[d.ft == 2].groupby("st").lv.agg(lambda s: (s >= thr).mean()); w = d.st.value_counts(); return float(sum(w[k] * a.get(k, (d[d.ft == 2].lv >= thr).mean()) for k in w.index))
for thr, nm in ((3, "confirmed"), (2, "confirmed_or_probable")):
    b = [est(t.sample(len(t), replace=True, random_state=i), thr) for i in range(1000)]; out[nm] = dict(found=int((t.lv >= thr).sum()), of_pairs=len(t), expected_if_all_open=round(est(t, thr), 1), ci=[round(x, 1) for x in np.quantile(b, [.025, .975])])
print(t.groupby(["st", "ft"]).lv.agg(["size", lambda s: (s >= 2).sum()]).unstack().to_string()); print(json.dumps(out)); (ROOT / "tables/missing_text_estimate.json").write_text(json.dumps(out, indent=1))
