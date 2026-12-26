"""Exploratory follow-up: rank by the chance and size of an OMISSION. Plus controls C1, C2. python 08_followup.py <tier> <scenario>
-> tables/followup_<tier>_<sc>.csv, tables/controls_<tier>.csv"""
import pickle, sys, importlib
import numpy as np, pandas as pd
import auditlib as al
from common_load import load_run
P4 = importlib.import_module("04_perror"); corrected = P4.corrected
tier, sc = sys.argv[1:3]; rng = np.random.default_rng(3)
T = pickle.load(open(al.BET / f"work/scored_{tier}.pkl", "rb")); cache = al.BET / f"work/follow_{tier}.pkl"
if cache.exists():
    F = pickle.load(open(cache, "rb"))
else:
    F, runs = {}, {}
    for t in T:
        if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
        b = runs[t["p"]]["bank"]; st = al.State(b, t["rows"], t["ref"]); S, A = t["S"], t["A"]
        un = A[~A.sel].groupby("pmid").infl.mean() if len(A) else {}
        F[t["p"], t["c"]] = dict(infl_add=np.array([s.infl if s.state != "in" else un.get(s.pmid, 0.0) for s in S.itertuples()]), infl_rm=np.where(S.state == "in", S.infl, 0.0))
    pickle.dump(F, open(cache, "wb"))
def prior(sc, held):
    """Share wrong by kind of decision (in the map / none selected / excluded), other projects only, projects weighted equally."""
    X = pd.concat([t["S"].assign(project=t["p"], u=True if sc == "lenient" else t["S"].seen if sc == "strict" else t["S"].window) for t in T if t["p"] != held]); X = X[X.u.astype(bool)]
    return X.groupby(["state", "project"])[f"err_{sc}"].mean().groupby("state").mean().to_dict()


err_a, err_r, use, gain, runs = [], [], [], [], {}
for t in T:
    if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
    S = t["S"]; tr = corrected(S, sc); f = F[t["p"], t["c"]]; S["infl_add"], S["infl_rm"] = f["infl_add"], f["infl_rm"]
    t["add"], t["drop"] = [a - c for a, c in zip(tr, S.cur)], [c - a for a, c in zip(tr, S.cur)]
    st = al.State(runs[t["p"]]["bank"], t["rows"], t["ref"]); r0 = st.r2_ref()
    err_a.append(np.array([bool(x) for x in t["add"]])); err_r.append(np.array([bool(x) for x in t["drop"]]))
    use.append(np.ones(len(S), bool) if sc == "lenient" else (S.seen if sc == "strict" else S.window).to_numpy(bool))
    gain.append(np.array([st.what_if(a, d, True)[1] - r0 if a or d else 0.0 for a, d in zip(t["add"], t["drop"])]))
feat = lambda S: P4.fs(S).assign(ia=np.log(S.infl_add + 1e-6), ir=np.log(S.infl_rm + 1e-6))
Pa, ca = P4.lopo(T, "S", feat, err_a, use); Pr, _ = P4.lopo(T, "S", feat, err_r, use)
rows, coef = [], {}
for p in {t["p"] for t in T}:
    X = np.vstack([np.c_[pa * t["S"].infl_add, pr * t["S"].infl_rm] for t, pa, pr in zip(T, Pa, Pr) if t["p"] != p]); y = np.concatenate([g for t, g in zip(T, gain) if t["p"] != p])
    coef[p] = np.linalg.lstsq(X, y, rcond=None)[0]
print("fitted value per unit of influence (add, remove), range over folds:", np.round(np.min(list(coef.values()), 0), 3), np.round(np.max(list(coef.values()), 0), 3))
from sklearn.metrics import roc_auc_score
print("AUC for 'something is missing here' (project-mean): %.3f" % pd.Series([roc_auc_score(e[u], q[u]) if 0 < e[u].sum() < u.sum() else np.nan for e, q, u in zip(err_a, Pa, use)]).groupby([t["p"] for t in T]).mean().mean())
runs = {}
for t, pa, pr, ea in zip(T, Pa, Pr, err_a):
    if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
    b, S = runs[t["p"]]["bank"], t["S"]; st0 = al.State(b, t["rows"], t["ref"]); before = st0.r2_ref()
    U = lambda L: set().union(*L); st = st0.copy(); st.apply(U(t["add"]), U(t["drop"])); full = st.r2_ref(); c = coef[t["p"]]
    pri = prior(sc, t["p"]); n = len(S); listsc = dict(infl_x_prior=S.infl * S.state.map(pri).astype(float), foci_x_prior=S.foci.fillna(0) * S.state.map(pri).astype(float), infl=S.infl, foci_in_map=np.where(S.state == 'in', S.foci.fillna(0), -1.0), omit_x_p=pa * S.infl_add, signed=c[0] * pa * S.infl_add + c[1] * pr * S.infl_rm, p_add=pa, infl_add_only=S.infl_add, foci=S.foci.fillna(0), infl_x_p=S.infl * S[f"p_{sc}"], known_omission=S.infl_add * ea)
    for nm, s in listsc.items():
        o = np.argsort(-np.asarray(s, float), kind="stable")[:100]; st = st0.copy()
        for i, j in enumerate(o, 1):
            st.apply(t["add"][j], t["drop"][j], refresh=False)
            if i in al.KS: st._refresh(); rows.append(dict(project=t["p"], column=t["c"], strategy=nm, k=i, gain=st.r2_ref() - before, avail=full - before, found_omissions=int(ea[o[:i]].sum()), n_omissions=int(ea.sum())))
        if n < 100:
            st._refresh()
            for k in al.KS:
                if k > n: rows.append(dict(project=t["p"], column=t["c"], strategy=nm, k=k, gain=st.r2_ref() - before, avail=full - before, found_omissions=int(ea[o].sum()), n_omissions=int(ea.sum())))
X = pd.DataFrame(rows); X["share"] = X.gain / X.avail; X.to_csv(al.BET / f"tables/followup_{tier}_{sc}.csv", index=False)
import re; src = open(al.HERE / "06_summary.py").read(); ns = dict(np=np, rng=np.random.default_rng(0), B=10000); exec(src[src.index("def boot("):src.index("def load(")], ns); boot = ns["boot"]
U = X[X.avail >= .02]
for k in (10, 20, 50):
    W = U[U.k == k].pivot(index=["project", "column"], columns="strategy", values="share"); pj = W.index.get_level_values(0).tolist(); print(f"\n{tier} {sc} k={k}, {len(W)} targets")
    for s in listsc:
        l, h = boot(W[s], pj); d = W[s] - W.foci; a, z = boot(d, pj); G = X[(X.k == k) & (X.strategy == s)]; pl, ph = boot(G.gain, G.project.tolist(), G.avail)
        print(f"  {s:15s} share {W[s].mean():.3f} [{l:.3f},{h:.3f}]  minus most-foci {d.mean():+.3f} [{a:+.3f},{z:+.3f}]  pooled {G.gain.sum()/G.avail.sum():.3f} [{pl:.3f},{ph:.3f}]  omissions found {G.found_omissions.mean():.1f} of {G.n_omissions.mean():.1f}")
PT = pd.DataFrame([dict(tier=tier, scenario=sc, kind=k, share_wrong=v) for k, v in prior(sc, None).items()]); PT.to_csv(al.BET / f"tables/priors_{tier}_{sc}.csv", index=False); print(PT.round(3).to_string(index=False))
if sc == "lenient" and not (al.BET / f"tables/controls_{tier}.csv").exists():
    out, runs = [], {}
    for t in T:
        if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
        b, S, A = runs[t["p"]]["bank"], t["S"], t["A"]; r = lambda R: al.State(b, R, t["ref"]).r2_ref(); U = lambda L: set().union(*L)
        ad, dr = U(t["add"]), U(t["drop"]); cur = sorted(U(S.cur)); uns = sorted(set(A.k[~A.sel]) - ad)
        out.append(dict(project=t["p"], column=t["c"], before=r(t["rows"]), drop_wrong=r(t["rows"] - dr), drop_random=np.mean([r(t["rows"] - set(rng.choice(cur, len(dr), replace=False).tolist())) for _ in range(20)]),
                        add_missed=r(t["rows"] | ad), add_random=np.mean([r(t["rows"] | set(rng.choice(uns, min(len(ad), len(uns)), replace=False).tolist())) for _ in range(20)]) if ad and uns else r(t["rows"])))
    C = pd.DataFrame(out); C.to_csv(al.BET / f"tables/controls_{tier}.csv", index=False)
    for c in ("drop_wrong", "drop_random", "add_missed", "add_random"):
        v = C[c] - C.before; l, h = boot(v, C.project.tolist()); print(f"control {c:12s} {v.mean():+.3f} [{l:+.3f},{h:+.3f}]")
    v = C.drop_wrong - C.drop_random; l, h = boot(v, C.project.tolist()); print(f"wrong minus random removal {v.mean():+.3f} [{l:+.3f},{h:+.3f}]")
