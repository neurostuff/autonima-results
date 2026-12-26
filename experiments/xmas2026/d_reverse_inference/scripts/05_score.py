"""Score claims, run the nulls and leak tests. Writes per-claim scores to work/ (private) and aggregates to tables/."""
import json, sys
import numpy as np, pandas as pd
from engine import *; from masks import points, M, GMPTS
D = HERE.parent; W = D/'work'; rng = np.random.default_rng(20261225); NB = 1500
papers = {x['pid']: x for x in json.load(open(W/'papers.json'))}
df = pd.DataFrame(json.load(open(W/'claims_primary.json'))); allc = len(df)
C = Corpus(); Tt = Corpus(tags='topics'); con = np.array(C.con); dom = np.array([C.dom[c] for c in con])
def locpts(r, how='best'):
    if len(r.peaks_mni) and how != 'mask': return np.array(r.peaks_mni, float)
    return points(r.region_id, r.hemi) if how != 'peak' else None
df['loc'] = [locpts(r) for r in df.itertuples()]; df['loc_type'] = ['peak' if len(p) else 'mask' for p in df.peaks_mni]
df = df[df.concept.notna() & df['loc'].notna()].reset_index(drop=True); n = len(df)
ci = np.array([C.ci[c] for c in df.concept]); pid = df.pid.to_numpy(dtype=object).astype(str); era = df.era.to_numpy(dtype=object).astype(str); eras = sorted(set(era))
yr = np.array([int(papers[p]['date'][:4]) for p in pid]); own = [C.idx.get(papers[p]['pmid']) for p in pid]
def keepmask(i, k=None):
    k = np.ones(C.n, bool) if k is None else k.copy()
    if own[i] is not None: k[own[i]] = False
    return k
ACT = {}
def act(p, r):
    k = (p.tobytes(), r)
    if k not in ACT: ACT[k] = C.act(p, r).astype(np.float32)
    return ACT[k]
def logbf(ptsl, corpus=C, r=R, strat=False, keepf=None):
    """batched version of Corpus.bf / bf_strat; the claim's own paper is subtracted row by row (checked against engine.py below)"""
    L = np.full((len(ptsl), len(con)), np.nan); B = np.full(len(ptsl), np.nan); T = corpus.T.astype(np.float32)
    ii = np.array([i for i, p in enumerate(ptsl) if p is not None])
    grp = {0: (np.ones(C.n, bool), ii)} if keepf is None else {y: (np.nan_to_num(np.asarray(keepf(y)), nan=0).astype(bool), ii[yr[ii] == y]) for y in np.unique(yr[ii])}
    for base, ix in grp.values():
        A = np.stack([act(ptsl[i], r) for i in ix]); o = np.array([own[i] if own[i] is not None and base[own[i]] else -1 for i in ix]); h = o >= 0; g = np.where(h)[0]
        def sums(m):
            t, a = T[m], A[:, m]; k = (a@t).astype(float); s0 = a.sum(1, dtype=float); nT = np.repeat(t.sum(0, dtype=float)[None], len(ix), 0); N = np.full(len(ix), m.sum(), float)
            for q in g:
                if m[o[q]]: v = float(A[q, o[q]]); k[q] -= v*T[o[q]]; s0[q] -= v; nT[q] -= T[o[q]]; N[q] -= 1
            return k, s0[:, None], nT, N[:, None]
        if not strat:
            k, s0, nT, N = sums(base); p0 = np.maximum(s0/N, 1e-4); L[ix] = np.log(((k+M0*p0)/(nT+M0))/((s0-k+M0*p0)/(N-nT+M0))); B[ix] = (s0/N)[:, 0]
        else:
            Q = 8; st = np.digitize(C.npk, np.quantile(C.npk, np.linspace(0, 1, Q+1)[1:-1])); num = den = 0
            for z in range(Q): k, s0, n1, N = sums(base&(st == z)); p = s0/N; num = num+(k+M0/Q*p)*(N-n1)/N; den = den+(s0-k+M0/Q*p)*n1/N
            L[ix] = np.log(num/np.maximum(den, 1e-9)); B[ix] = np.nan
    return L, B
def pairstats(L, sub=None, same_domain=False, distinct=False):
    """U[i,j]=P(real i beats process of claim j at location i); mask of valid j (other papers)"""
    real = L[np.arange(n), ci]; X = L[:, ci]; U = (real[:, None] > X)+.5*(real[:, None] == X); V = pid[:, None] != pid[None, :]
    if same_domain: V &= dom[ci][:, None] == dom[ci][None, :]
    if distinct: V &= ci[:, None] != ci[None, :]
    if sub is not None: V = V & sub[:, None] & sub[None, :]
    V = V & np.isfinite(real)[:, None]
    return U, V, X
def rat(a, d, w):
    ok = d > 0; r = np.divide(a, d, out=np.zeros_like(a), where=ok); ww = w*ok; return (ww*r).sum(0)/np.maximum(ww.sum(0), 1e-12)
def wauc(U, V, w): V = V.astype(float); return rat((U*V)@w, V@w, w)
up = np.unique(pid); pix = {p: i for i, p in enumerate(up)}; pj = np.array([pix[p] for p in pid])
WB = np.stack([np.ones(n)]+[np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[pj].astype(float) for _ in range(NB)], 1); BW = WB[:, 1:].T
def ci95(f): b = np.asarray(f(WB), float); return [float(b[0])]+[float(x) for x in np.nanpercentile(b[1:], [2.5, 97.5])]
def auc(L, **k): U, V, _ = pairstats(L, **k); return ci95(lambda w: wauc(U, V, w))
def wmean(x, sub=None):
    x = np.asarray(x, float); s = np.isfinite(x) if sub is None else np.isfinite(x)&sub
    return lambda w: (x[s][:, None]*w[s]).sum(0)/np.maximum(w[s].sum(0), 1e-12)
def shufmean(X, V, f=lambda z: z): V = V.astype(float); Z = np.where(V > 0, f(X), 0).astype(float); return lambda w: rat(Z@w, V@w, w)
out = {}; L, B0 = logbf(list(df['loc']))
for i in rng.integers(0, n, 5): assert np.allclose(L[i], np.log(C.bf(C.act(df['loc'][i]), keepmask(i))[0]), atol=1e-4), 'batched BF disagrees with engine.py'
print('batched BF matches engine.py', flush=True)
real = L[np.arange(n), ci]; df['logbf'] = real; df['base'] = B0
U, V, X = pairstats(L); 
out['n_claims'] = n; out['n_papers'] = len(up)
out['AUC_primary'] = auc(L); out['AUC_primary_distinct'] = auc(L, distinct=True); out['AUC_within_domain'] = auc(L, same_domain=True); out['AUC_within_domain_distinct'] = auc(L, same_domain=True, distinct=True)
out['GM_BF_real'] = np.exp(ci95(wmean(real))).tolist(); out['GM_BF_shuffled'] = np.exp(ci95(shufmean(X, V))).tolist()
_, Vd, _ = pairstats(L, same_domain=True, distinct=True); out['GM_BF_shuffled_within_domain_distinct'] = np.exp(ci95(shufmean(X, Vd))).tolist()
l3 = np.log(3); out['share_BF3_real'] = ci95(wmean(real >= l3)); out['share_BF3_shuffled'] = ci95(shufmean(X, V, lambda z: (z >= l3).astype(float)))
out['share_BF_lt1_real'] = ci95(wmean(real < 0)); out['share_BF_lt1_shuffled'] = ci95(shufmean(X, V, lambda z: (z < 0).astype(float)))
rank = (L > real[:, None]).sum(1)+1; df['rank'] = rank; out['median_rank_of_113'] = [float(np.median(rank))]+np.percentile([np.median(np.repeat(rank, w.astype(int))) for w in BW[:1000]], [2.5, 97.5]).tolist()
Rk = (-L).argsort(1).argsort(1)+1; out['median_rank_shuffled'] = float(np.median(Rk[:, ci][V])); out['share_top10pct_real'] = ci95(wmean(rank <= 12)); out['share_top10pct_shuffled'] = ci95(shufmean(Rk[:, ci], V, lambda z: (z <= 12).astype(float)))
# verdict classes
vd = []; VM = np.empty(L.shape, object)
for i in range(n): VM[i] = C.verdict(np.exp(L[i]), C.bf_se(C.act(df['loc'][i]), keepmask(i)))
df['verdict'] = VM[np.arange(n), ci]; VX = VM[:, ci]
for v in ('SUPPORTED','WEAK','NOT SUPPORTED'): out[f'verdict_{v}'] = dict(real=ci95(wmean(df.verdict.values == v)), shuffled=ci95(shufmean((VX == v).astype(float), V)))
# posteriors
prev = C.T.mean(0)[ci]; bf = np.exp(real); df['post50'] = bf/(1+bf); df['post_base'] = bf*prev/(bf*prev+1-prev); out['median_posterior_prior50'] = float(df.post50.median()); out['median_posterior_baserate'] = float(df.post_base.median()); out['median_prevalence'] = float(np.median(prev))
# null b: concept matched on frequency (10 nearest in study count)
nT = C.T.sum(0); nb = np.array([[j for j in np.argsort(np.abs(np.log(nT)-np.log(nT[c]))) if j != c][:10] for c in range(len(con))]); XB = np.take_along_axis(L, nb[ci], 1)
out['nullb_AUC'] = ci95(wmean(((real[:, None] > XB)+.5*(real[:, None] == XB)).mean(1))); out['nullb_GM_BF'] = np.exp(ci95(wmean(XB.mean(1)))).tolist()
# null c: mirror and random grey matter
lat = np.array([abs(np.mean(p[:, 0])) > 12 and (np.sign(p[:, 0]) == np.sign(p[0, 0])).mean() > .99 for p in df['loc']])
Lm, _ = logbf([p*[-1, 1, 1] if l else None for p, l in zip(df['loc'], lat)]); rm = Lm[np.arange(n), ci]; out['nullc_mirror_n'] = int(lat.sum()); out['nullc_mirror_GM_BF'] = np.exp(ci95(wmean(rm))).tolist(); out['nullc_mirror_real_same_claims_GM_BF'] = np.exp(ci95(wmean(real, lat))).tolist(); out['nullc_mirror_AUC'] = ci95(wmean(np.where(lat, (real > rm)+.5*(real == rm), np.nan)))
def rgm(p):
    if len(p) <= 8: return GMPTS[rng.integers(0, len(GMPTS), len(p))]
    s = GMPTS[rng.integers(0, len(GMPTS))]; return GMPTS[np.argsort(((GMPTS-s)**2).sum(1))[:len(p)]]
rr = np.stack([logbf([rgm(p) for p in df['loc']])[0][np.arange(n), ci] for _ in range(10)], 1); out['nullc_randomGM_GM_BF'] = np.exp(ci95(wmean(rr.mean(1)))).tolist(); out['nullc_randomGM_AUC'] = ci95(wmean(((real[:, None] > rr)+.5*(real[:, None] == rr)).mean(1)))
UV = U*V; Vf = V.astype(float); UVW, VWs = UV@WB, Vf@WB
at = lambda sub: (lambda w: rat((UVW if w is WB else UV@w)[sub], (VWs if w is WB else Vf@w)[sub], w[sub]))
# robustness
alt = {}
for nm, kw in {'radius6': dict(r=6.), 'radius10': dict(r=10.), 'volume_stratified': dict(strat=True)}.items(): L2, _ = logbf(list(df['loc']), **kw); alt[nm] = dict(AUC=auc(L2), GM_BF=np.exp(ci95(wmean(L2[np.arange(n), ci]))).tolist(), AUC_within_domain_distinct=auc(L2, same_domain=True, distinct=True))
L2, _ = logbf(list(df['loc']), corpus=Tt); alt['LDA200_topics'] = dict(AUC=auc(L2), GM_BF=np.exp(ci95(wmean(L2[np.arange(n), ci]))).tolist(), median_phi=float(np.median(Tt.phi[ci])))
hasp = (df.loc_type == 'peak').to_numpy(); inm = df.region_id.isin(M).values
Lk, _ = logbf([p if h else None for p, h in zip(df['loc'], hasp)]); Lms, _ = logbf([points(r.region_id, r.hemi) for r in df.itertuples()]); both = hasp & inm
alt['own_peak_only'] = dict(n=int(hasp.sum()), AUC=auc(L, sub=hasp), GM_BF=np.exp(ci95(wmean(real, hasp))).tolist()); alt['no_peak_mask_only'] = dict(n=int((~hasp).sum()), AUC=auc(L, sub=~hasp), GM_BF=np.exp(ci95(wmean(real, ~hasp))).tolist()); alt['all_as_atlas_mask'] = dict(n=int(inm.sum()), AUC=auc(Lms, sub=inm), GM_BF=np.exp(ci95(wmean(Lms[np.arange(n), ci], inm))).tolist())
for nm, s in {'excluding_implied': df.strength.to_numpy(dtype=object) != 'implied', 'asserted': df.strength.to_numpy(dtype=object) == 'asserted', 'hedged': df.strength.to_numpy(dtype=object) == 'hedged', 'implied': df.strength.to_numpy(dtype=object) == 'implied', 'cited': df.cited.values.astype(bool), 'uncited': ~df.cited.values.astype(bool), 'direction_more': df.direction.to_numpy(dtype=object) == 'more', 'direction_less': df.direction.to_numpy(dtype=object) == 'less'}.items(): alt[nm] = dict(n=int(s.sum()), AUC=ci95(at(s)), GM_BF=np.exp(ci95(wmean(real, s))).tolist())
Lr, _ = logbf([np.array(r.peaks_raw, float) if len(r.peaks_raw) else l for r, l in zip(df.itertuples(), df['loc'])]); alt['all_matched_peaks_as_printed'] = dict(AUC=auc(Lr), GM_BF=np.exp(ci95(wmean(Lr[np.arange(n), ci]))).tolist())
offtask = np.array([C.dom[k] not in {C.dom[c] for c in d if c in C.dom} for d, k in zip(df.designed, df.concept)]); alt['process_outside_designed_domain'] = dict(n=int(offtask.sum()), AUC=ci95(at(offtask)), GM_BF=np.exp(ci95(wmean(real, offtask))).tolist()); alt['process_inside_designed_domain'] = dict(n=int((~offtask).sum()), AUC=ci95(at(~offtask)), GM_BF=np.exp(ci95(wmean(real, ~offtask))).tolist())
Uw, Vw, _ = pairstats(L, same_domain=True, distinct=True); UVw = Uw*Vw; atw = lambda sub: (lambda w: rat((UVw@w)[sub], (Vw.astype(float)@w)[sub], w[sub])); alt['process_outside_designed_domain']['AUC_within_domain_distinct'] = ci95(atw(offtask))
imp = df.strength.to_numpy(dtype=object) == 'implied'; cnt = np.bincount(pj, minlength=len(up))[pj].astype(float); eq = 1/cnt
def ateq(s):
    c = np.bincount(pj[s], minlength=len(up))[pj].astype(float); e = np.where(s, 1/np.maximum(c, 1), 0)[:, None]; q = eq[:, None]
    return lambda w: rat((UV@(w*q))[s], (Vf@(w*q))[s], (w*e)[s])
alt['equal_weight_per_paper'] = dict(AUC=ci95(ateq(np.ones(n, bool)))); alt['equal_weight_per_paper_excluding_implied'] = dict(AUC=ci95(ateq(~imp)))
out['robustness'] = alt
# before vs after publication (vocabulary circularity)
s = np.isin(yr, range(2009, 2015)); Lb, _ = logbf([p if q else None for p, q in zip(df['loc'], s)], keepf=lambda y: C.year <= y); La, _ = logbf([p if q else None for p, q in zip(df['loc'], s)], keepf=lambda y: C.year > y)
g = np.arange(n); out['prior_vs_later_literature'] = dict(n=int(s.sum()), years='claims published 2009-2014', AUC_prior=auc(Lb, sub=s), AUC_later=auc(La, sub=s), GM_BF_prior=np.exp(ci95(wmean(Lb[g, ci], s))).tolist(), GM_BF_later=np.exp(ci95(wmean(La[g, ci], s))).tolist(), corr=float(np.corrcoef(Lb[g, ci][s], La[g, ci][s])[0, 1]))
# eras: each era's claims against processes claimed anywhere
out['era'] = {e: dict(n=int((era == e).sum()), papers=int(len(set(pid[era == e]))), AUC=ci95(at(era == e)), GM_BF=np.exp(ci95(wmean(real, era == e))).tolist(), share_BF3=ci95(wmean(real >= l3, era == e))) for e in eras}
f0, f1 = at(era == eras[0]), at(era == eras[-1]); out['era_AUC_last_minus_first'] = ci95(lambda w: f1(w)-f0(w)); m0, m1 = wmean(real, era == eras[0]), wmean(real, era == eras[-1]); out['era_logBF_last_minus_first'] = ci95(lambda w: m1(w)-m0(w))
# regional base rate (tertiles) and region families
q = np.quantile(B0, [1/3, 2/3]); t = np.digitize(B0, q); out['base_rate'] = {k: dict(n=int((t == j).sum()), range=[float(B0[t == j].min()), float(B0[t == j].max())], AUC=ci95(at(t == j)), GM_BF=np.exp(ci95(wmean(real, t == j))).tolist(), share_BF3=ci95(wmean(real >= l3, t == j))) for j, k in enumerate(('low','mid','high'))}
fam = df.groupby('family').agg(n=('logbf','size'), papers=('pid','nunique'), GM_BF=('logbf', lambda x: np.exp(x.mean())), share_BF3=('logbf', lambda x: (x >= l3).mean()), median_rank=('rank','median'), base=('base','mean')).reset_index(); fam['AUC'] = [at((df.family == f).values)(np.ones((n, 1)))[0] for f in fam.family]; fam = fam[fam.papers >= 5].sort_values('n', ascending=False); fam.round(3).to_csv(W/'by_region_family_noci.csv', index=False)   # public version with intervals: 07_tool_calibration.py
dm = df.groupby('domain').agg(n=('logbf','size'), papers=('pid','nunique'), GM_BF=('logbf', lambda x: np.exp(x.mean())), share_BF3=('logbf', lambda x: (x >= l3).mean()), median_rank=('rank','median')).reset_index(); dm['AUC'] = [at((df.domain == f).values)(np.ones((n, 1)))[0] for f in dm.domain]; dm[dm.papers >= 5].sort_values('n', ascending=False).round(3).to_csv(D/'tables'/'by_process_domain.csv', index=False)
# the task's own designed process at the same location (exploratory)
dz = [[C.ci[c] for c in d if c in C.ci and c != k] for d, k in zip(df.designed, df.concept)]; dl = np.array([L[i, d].max() if d else np.nan for i, d in enumerate(dz)]); s = np.isfinite(dl); out['designed_process_same_location'] = dict(n=int(s.sum()), GM_BF_designed=np.exp(ci95(wmean(dl))).tolist(), GM_BF_inferred=np.exp(ci95(wmean(real, s))).tolist(), share_designed_higher=ci95(wmean(np.where(s, dl > real, np.nan))))
json.dump(out, open(D/'tables'/'results.json', 'w'), indent=1); df['L'] = [x.round(4).tolist() for x in L]; df.drop(columns=['loc']).to_json(W/'claims_scored.json', orient='records'); np.save(W/'L.npy', L)
print(json.dumps(out, indent=1, default=float))
