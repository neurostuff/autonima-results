"""Blind second coding vs primary coding on the double-coded papers. Aggregates only."""
import json, sys, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
D = Path(__file__).resolve().parents[1]; W = D/'work'
P = pd.DataFrame(json.load(open(W/'claims_primary.json'))); S = pd.DataFrame(json.load(open(W/'claims_second.json'))); meta = json.load(open(W/'second_meta.json')); pm = {x['pid']: x for x in json.load(open(W/'primary_meta.json'))}
pids = [x['pid'] for x in meta]; P = P[P.pid.isin(pids)]; el = [(pm[x['pid']]['eligible'], x['eligible']) for x in meta]
def ng(q): w = re.findall(r'\w+', q.lower()); return {tuple(w[i:i+5]) for i in range(len(w)-4)}
def sim(a, b):
    if a.family != b.family: return 0
    same = a.concept is not None and a.concept in b.concepts or b.concept is not None and b.concept in a.concepts; sib = a.domain == b.domain and isinstance(a.domain, str)
    near = a.para == b.para or bool(ng(a.quote) & ng(b.quote))
    return 0 if not (near or same) else 1+4*same+2*sib+near+(a.region_id == b.region_id)
def match(A, B):
    pr = []
    for p in pids:
        a, b = [list(x[x.pid == p].itertuples()) for x in (A, B)]
        if a and b:
            M = np.array([[sim(i, j) for j in b] for i in a], float); r, c = linear_sum_assignment(-M); pr += [(a[i], b[j]) for i, j in zip(r, c) if M[i, j] > 0]
    return pr
pr = match(P, S); nP, nS, m = len(P), len(S), len(pr)
def sc(f): return np.array([f(a, b) for a, b in pr], float)
same_reg = sc(lambda a, b: a.region_id == b.region_id); same_con = sc(lambda a, b: (a.concept in b.concepts if a.concept else not b.concept) or (b.concept in a.concepts if b.concept else False)); sib = sc(lambda a, b: a.domain == b.domain if a.concept and b.concept else a.concept == b.concept)
ok = (same_reg*0+1)*np.maximum(same_con, sib); strict = int(ok.sum()); rng = np.random.default_rng(3); pp = np.array([a.pid for a, b in pr])
cP, cS, cM, cK = [np.array([f(p) for p in pids]) for f in (lambda p: (P.pid == p).sum(), lambda p: (S.pid == p).sum(), lambda p: (pp == p).sum(), lambda p: ok[pp == p].sum())]
bs = []; 
for _ in range(4000): i = rng.integers(0, len(pids), len(pids)); bs.append((2*cM[i].sum()/(cP[i].sum()+cS[i].sum()), 2*cK[i].sum()/(cP[i].sum()+cS[i].sum()), cK[i].sum()/max(cM[i].sum(), 1)))
q = np.percentile(bs, [2.5, 97.5], 0).T.round(3).tolist()
out = dict(papers=len(pids), eligibility_agree=float(np.mean([a == b for a, b in el])), claims_primary=nP, claims_second=nS, matched=m, detection_F1=2*m/(nP+nS), detection_F1_ci=q[0], recall_of_primary_vs_second=m/nS, share_of_primary_found_by_second=m/nP,
  strict_F1_region_and_process=2*strict/(nP+nS), strict_F1_ci=q[1], among_matched=dict(same_region_id=float(same_reg.mean()), same_region_family=1.0, same_process=float(same_con.mean()), same_or_sibling_process=float(np.maximum(same_con, sib).mean()), same_or_sibling_ci=q[2], region_and_process=float((same_reg*np.maximum(same_con, sib)).mean()), strength=float(sc(lambda a, b: a.strength == b.strength).mean()), cited=float(sc(lambda a, b: a.cited == b.cited).mean()), direction=float(sc(lambda a, b: a.direction == b.direction).mean())),
  claims_per_paper_corr=float(np.corrcoef(cP, cS)[0, 1]))
print(json.dumps(out, indent=1)); json.dump(out, open(D/'tables'/'agreement.json', 'w'), indent=1)
