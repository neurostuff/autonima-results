"""How often each linter verdict appears for textbook pairs, real claims, and shuffled claims (aggregates only)."""
import json
import numpy as np, pandas as pd
from engine import *; from masks import points
D = HERE.parent; W = D/'work'; C = Corpus(); KV = ['SUPPORTED','NOT SPECIFIC','WEAK','NOT SUPPORTED']; rng = np.random.default_rng(7)
papers = {x['pid']: x for x in json.load(open(W/'papers.json'))}; df = pd.DataFrame(json.load(open(W/'claims_primary.json'))); T = pd.read_table(HERE/'textbook_pairs.tsv')
def run(P, own=None):
    v = C.act(P); k = np.ones(C.n, bool)
    if own is not None: k[own] = False
    b = C.bf(v, k)[0]; return np.log(b), C.tool_verdict(b, C.bf_se(v, k))
tb = [run(points(r.region, r.hemi)) for r in T.itertuples()]; tj = [C.ci[c] for c in T.concept]
rows = [r for r in df.itertuples() if isinstance(r.concept, str) and (len(r.peaks_mni) or points(r.region_id, r.hemi) is not None)]
cl = [run(np.array(r.peaks_mni, float) if len(r.peaks_mni) else points(r.region_id, r.hemi), C.idx.get(papers[r.pid]['pmid'])) for r in rows]
ci = np.array([C.ci[r.concept] for r in rows]); pid = np.array([r.pid for r in rows]); up = np.unique(pid); n = len(rows); VM = np.stack([c[1] for c in cl]); L = np.stack([c[0] for c in cl])
real = VM[np.arange(n), ci]; off = pid[:, None] != pid[None]; X = VM[:, ci]
def boot(f): 
    b = [f(np.concatenate([np.where(pid == p)[0] for p in rng.choice(up, len(up))])) for _ in range(1000)]; return [float(f(np.arange(n)))]+np.percentile(b, [2.5, 97.5]).tolist()
out = {v: dict(textbook=float(np.mean([t[1][j] == v for t, j in zip(tb, tj)])), real=boot(lambda i, v=v: (real[i] == v).mean()), shuffled=float((X == v)[off].mean())) for v in KV}
tl = np.array([t[0][j] for t, j in zip(tb, tj)]); ts = np.mean([t[0][k] for t, j in zip(tb, tj) for k in tj if k != j]); rl = L[np.arange(n), ci]; sh = L[:, ci][off].mean()
out['position_between_shuffled_and_textbook_logBF'] = boot(lambda i: (rl[i].mean()-sh)/(tl.mean()-ts)); out['textbook_GM_BF'], out['textbook_shuffled_GM_BF'] = float(np.exp(tl.mean())), float(np.exp(ts))
# like for like: textbook pairs scored at single random points of the region, and real claims scored on atlas masks
pt = [run(q[None]) + (j,) for r, j in zip(T.itertuples(), tj) for q in points(r.region, r.hemi)[rng.integers(0, len(points(r.region, r.hemi)), 40)]]; grp = np.repeat(np.arange(len(T)), 40)
def aucT(LL, js, gs): return float(np.mean([np.mean([(l[j] > l[k])+.5*(l[j] == l[k]) for k in tj if k != j]) for l, j in zip(LL, js)]))
out['textbook_at_single_points'] = dict({v: float(np.mean([q[1][q[2]] == v for q in pt])) for v in KV}, AUC=aucT([q[0] for q in pt], [q[2] for q in pt], grp), GM_BF=float(np.exp(np.mean([q[0][q[2]] for q in pt]))))
km = [i for i, r in enumerate(rows) if points(r.region_id, r.hemi) is not None]; mk = [run(points(rows[i].region_id, rows[i].hemi), C.idx.get(papers[rows[i].pid]['pmid'])) for i in km]; MV = np.stack([m[1] for m in mk]); kc, kp = ci[km], pid[km]; ko = kp[:, None] != kp[None]
out['real_on_atlas_masks'] = {v: float((MV[np.arange(len(km)), kc] == v).mean()) for v in KV}; out['shuffled_on_atlas_masks'] = {v: float((MV[:, kc] == v)[ko].mean()) for v in KV}
sp1 = np.array([len(r.peaks_mni) == 1 for r in rows]); out['real_single_peak'] = dict({v: float((real[sp1] == v).mean()) for v in KV}, n=int(sp1.sum()), GM_BF=float(np.exp(rl[sp1].mean())))
con = pd.Series([r.concept for r in rows]); r0 = pd.DataFrame(dict(concept=con, pid=pid, lb=rl)); g = r0.groupby('concept').agg(n=('lb','size'), papers=('pid','nunique'), GM_BF=('lb', lambda x: np.exp(x.mean()))); out['most_claimed'] = g[g.papers >= 8].sort_values('n', ascending=False).round(2).reset_index().to_dict('records')
# region families with intervals (families seen in >= 5 papers)
U = ((rl[:, None] > L[:, ci])+.5*(rl[:, None] == L[:, ci]))*off; ff = np.array([r.family for r in rows]); WB = np.stack([np.ones(n)]+[(np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)))[np.searchsorted(up, pid)].astype(float) for _ in range(1000)], 1); A = (U@WB)/np.maximum(off.astype(float)@WB, 1e-9); fr = []
for f in np.unique(ff):
    i = ff == f
    if len(set(pid[i])) < 5: continue
    a = (A[i]*WB[i]).sum(0)/np.maximum(WB[i].sum(0), 1e-9); a = np.where(WB[i].sum(0) > 0, a, np.nan); fr.append(dict(family=f, claims=int(i.sum()), papers=len(set(pid[i])), AUC=a[0], lo=np.nanpercentile(a[1:], 2.5), hi=np.nanpercentile(a[1:], 97.5), GM_BF=float(np.exp(rl[i].mean())), share_supported=float((real[i] == 'SUPPORTED').mean())))
pd.DataFrame(fr).sort_values('AUC', ascending=False).round(3).to_csv(D/'tables'/'by_region_family.csv', index=False)
json.dump(out, open(D/'tables'/'tool_calibration.json', 'w'), indent=1); print(json.dumps(out, indent=1))
