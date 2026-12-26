"""Instrument check fixed in PREDICTION.md: 28 textbook pairs vs the same locations with the other pairs' concepts."""
import json, numpy as np, pandas as pd
from engine import *; from masks import points
C = Corpus(); P = pd.read_table(HERE/'textbook_pairs.tsv'); L = []
for r in P.itertuples(): 
    b, p0, n = C.bf(C.act(points(r.region, r.hemi))); L.append(np.log(b)); P.loc[r.Index, ['BF','base','rank']] = [b[C.ci[r.concept]], p0, (b > b[C.ci[r.concept]]).sum()+1]
L = np.array(L); cj = [C.ci[c] for c in P.concept]
def auc(ix):
    o = []
    for i in ix:
        z = [L[i, cj[j]] for j in range(len(P)) if P.concept[j] != P.concept[i]]; x = L[i, cj[i]]; o.append(np.mean([(x > q)+.5*(x == q) for q in z]))
    return np.array(o)
a = auc(range(len(P))); rng = np.random.default_rng(1); bs = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(5000)]
print(P.round(3).to_string()); out = dict(auc=a.mean(), ci=np.percentile(bs, [2.5, 97.5]).tolist(), gm_bf=float(np.exp(np.log(P.BF).mean())), share_bf3=float((P.BF >= 3).mean()), median_rank=float(P['rank'].median()), n_concepts=len(C.con))
print(out); P.round(4).to_csv(HERE.parent/'tables'/'positive_control.csv', index=False); json.dump(out, open(HERE.parent/'tables'/'positive_control.json', 'w'), indent=1)
