"""Stopping rule: how much could the map still move? python 09_stopping.py <tier> <scenario> -> tables/stopping_<tier>_<sc>.csv
For an assumed error rate q among unchecked decisions, flip each at random with probability q and take the 5th percentile X
of r2(map now, map after flips). A contributing study is flipped by removing it; any other by adding one of its unselected
analyses (a random contributing row stands in when it has no coordinates). Truth: r2(map now, fully audited map)."""
import pickle, sys, importlib
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import beta
import auditlib as al
from common_load import load_run
corrected = importlib.import_module("03_items").corrected
tier, sc = sys.argv[1:3]; B, KCHK = 60, 20; rng = np.random.default_rng(11)
GRID = (.05, .1, .2, .3)
T = pickle.load(open(al.BET / f"work/scored_{tier}.pkl", "rb")); runs, out = {}, []
cp = lambda e, n: 1.0 if e >= n else beta.ppf(.95, e + 1, n - e)                    # one-sided 95% upper bound


def r2v(z0, z1):
    return np.corrcoef(z0, z1)[0, 1] ** 2 if z1.std() > 0 else 0.0


class Sim:
    """All unchecked decisions' flips as sparse rows, so one draw is a sparse sum."""
    def __init__(s, b, st, S, A, left):
        s.b, s.st, s.z0 = b, st, st.zmap(); pool = sorted(st.rows); un = A[~A.sel].groupby("pmid").k.apply(list).to_dict() if len(A) else {}
        s.isin = np.array([S.state.iloc[i] == "in" and bool(S.cur.iloc[i] & st.rows) for i in left]); s.fl = []
        for i, inn in zip(left, s.isin):
            c = S.iloc[i]; s.fl.append(sorted(c.cur & st.rows) if inn else [int(rng.choice(un.get(c.pmid) or c.an_rows or pool))])

    def draw(s, pick):
        cnt = s.st.count.copy(); rows = set(s.st.rows)
        for j in np.flatnonzero(pick):
            for k in s.fl[j]:
                if s.isin[j] and k in rows: cnt[s.b.vox(k)] -= 1; rows.discard(k)
                elif not s.isin[j] and k not in rows: cnt[s.b.vox(k)] += 1; rows.add(k)
        return r2v(s.z0, al.ztable(al.pb_tree(s.b.prop[sorted(rows)]))[cnt]) if rows else 0.0

    def X(s, q):
        q = np.broadcast_to(q, len(s.fl)); return np.percentile([s.draw(rng.random(len(q)) < q) for _ in range(B)], 5)


for t in T:
    if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
    b, S, A = runs[t["p"]]["bank"], t["S"].reset_index(drop=True), t["A"]; n = len(S)
    anr = A.groupby("pmid").k.apply(list).to_dict() if len(A) else {}; S["an_rows"] = [anr.get(p) for p in S.pmid]
    tr = corrected(S, sc); add, drop = [a - c for a, c in zip(tr, S.cur)], [c - a for a, c in zip(tr, S.cur)]; err = np.array([bool(a or d) for a, d in zip(add, drop)])
    st0 = al.State(b, t["rows"], t["ref"])
    inn = (S.state == "in").to_numpy()
    for mode in ("random20", "influence20"):
        if mode == "random20":                       # 10 of the studies in the map, 10 of the rest: a random check of each, so both rates can be bounded
            I, O = rng.permutation(np.flatnonzero(inn)), rng.permutation(np.flatnonzero(~inn)); chk = np.r_[I[:KCHK // 2], O[:KCHK // 2]]
        else: chk = np.argsort(-(S.infl * S[f"p_{sc}"]).to_numpy())[:KCHK]
        st = st0.copy()
        for j in chk: st.apply(add[j], drop[j], refresh=False)
        st._refresh(); left = np.setdiff1d(np.arange(n), chk)
        if not err[left].any() and not len(left): continue
        fin = st.copy()
        for j in left: fin.apply(add[j], drop[j], refresh=False)
        fin._refresh(); sim = Sim(b, st, S, A, left); li = inn[left]
        for thin in (1.0, .5, .25, .1):              # keep only a share of the real errors: a better pipeline with the same kinds of mistake
            for rep in range(1 if thin == 1 else 2):
                keep = err & (rng.random(n) < thin); f2 = st.copy()
                for j in left:
                    if keep[j]: f2.apply(add[j], drop[j], refresh=False)
                f2._refresh(); R = r2v(st.zmap(), f2.zmap()); qi, qo = keep[left][li].mean() if li.any() else 0, keep[left][~li].mean() if (~li).any() else 0
                row = dict(project=t["p"], column=t["c"], mode=mode, thin=thin, rep=rep, n_left=len(left), q_true=keep[left].mean(), q_in=qi, q_out=qo, r2_true=R, X_true_rate=sim.X(keep[left].mean()), X_true_strata=sim.X(np.where(li, qi, qo)))
                if mode == "random20":
                    ei, eo = keep[chk][inn[chk]].sum(), keep[chk][~inn[chk]].sum(); ni, no = inn[chk].sum(), (~inn[chk]).sum(); ui, uo = cp(ei, ni) if ni else 1, cp(eo, no) if no else 1
                    row.update(clean=int(ei + eo == 0), u_in=ui, u_out=uo, X_bound=sim.X(np.where(li, ui, uo)))
                out.append(row)
        if mode == "influence20":
            out += [dict(project=t["p"], column=t["c"], mode="grid", thin=np.nan, q_true=q, n_left=len(left), X_true_rate=sim.X(q)) for q in GRID]
    print(t["p"], t["c"], flush=True); pd.DataFrame(out).to_csv(al.BET / f"tables/stopping_{tier}_{sc}.csv", index=False)
X = pd.DataFrame(out); V = X[X["mode"] != "grid"]
for (m, th), g in V.groupby(["mode", "thin"]):
    c = lambda col: (g.r2_true >= g[col]).groupby(g.project).mean().mean()
    print(f"{m} errors kept {th:.0%}: true r2 {g.r2_true.mean():.3f}; covered at the true rate {c('X_true_rate'):.0%} (X {g.X_true_rate.mean():.3f}), at the true rate per group {c('X_true_strata'):.0%} (X {g.X_true_strata.mean():.3f})" + (f", at the 95% bound from checks {c('X_bound'):.0%} (X {g.X_bound.mean():.3f})" if m == "random20" else ""))
print(X[X["mode"] == "grid"].groupby("q_true").X_true_rate.describe().round(3).to_string())
