"""Merge the two reads, compute agreement (3 classes: overlap / different / cannot tell; and overlap at each confidence)."""
import glob, json
from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score as ck
ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "work/pairs_to_adjudicate.csv", dtype=str)
def load(d): return {x["pair_id"]: x for f in sorted(glob.glob(str(ROOT / d / "*.json"))) for x in json.load(open(f))["pairs"]}
A, S = load("work/adjudication/out"), load("work/second_read/out")
P["verdict"] = P.pair_id.map(lambda k: A[k]["verdict"]); P["confidence"] = P.pair_id.map(lambda k: A[k]["confidence"])
P["verdict2"] = P.pair_id.map(lambda k: S.get(k, {}).get("verdict")); P["confidence2"] = P.pair_id.map(lambda k: S.get(k, {}).get("confidence"))
def lev(v, c): return {"confirmed": 3, "probable": 2, "weak": 1}[c] if v in ("same", "partial") else 0
P["level"] = [lev(v, c) for v, c in zip(P.verdict, P.confidence)]; P["level2"] = [lev(v, c) if isinstance(v, str) else None for v, c in zip(P.verdict2, P.confidence2)]
P.to_csv(ROOT / "work/adjudicated_raw.csv", index=False)
print(pd.crosstab(P.role, [P.verdict, P.confidence]).to_string())
B = P[P.verdict2.notna()]; three = lambda v: v.replace({"same": "overlap", "partial": "overlap"})
print("double-read", len(B), "exact verdict", (B.verdict == B.verdict2).mean(), "3-class", (three(B.verdict) == three(B.verdict2)).mean(), "kappa3", ck(three(B.verdict), three(B.verdict2)))
print(pd.crosstab(B.level, B.level2)); 
for t in (3, 2, 1): x, y = B.level >= t, B.level2 >= t; print("level>=", t, "n1", x.sum(), "n2", y.sum(), "both", (x & y).sum(), "kappa", round(ck(x, y), 3), "pos.agree", round(2 * (x & y).sum() / max(1, x.sum() + y.sum()), 3))
