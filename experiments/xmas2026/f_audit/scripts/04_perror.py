"""P(decision is wrong), trained on the OTHER projects only. Adds p_<scenario> to the items. -> work/scored_<tier>.pkl, tables/perror_<tier>.csv"""
import pickle, sys, importlib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import auditlib as al
corrected = importlib.import_module("03_items").corrected
SCEN = ("lenient", "window", "strict")


def fs(S):
    st = S.state
    return pd.DataFrame(dict(conf=S.conf, conf_ab=S.conf_ab, none_sel=st == "none_selected", excl=st == "excluded", excl_nc=st == "excluded_nocoord",
                             n_an=np.log1p(S.n_an), n_sel=np.log1p(S.n_sel), frac=S.n_sel / S.n_an.clip(lower=1), foci=np.log1p(S.foci), typ=S.typ,
                             hedge=S.hedge, n_inc=S.n_inc, n_exc=S.n_exc, n_targets=S.n_targets, year=S.year)).astype(float)


def fa(A):
    return pd.DataFrame(dict(conf=A.conf, sel=A.sel, n_an=np.log1p(A.n_an), n_sel=np.log1p(A.n_sel), frac=A.n_sel / A.n_an, foci=np.log1p(A.foci), typ=A.typ,
                             typ_sel=A.typ * A.sel, hedge=A.hedge, n_inc=A.n_inc, n_exc=A.n_exc, n_targets=A.n_targets, sel_frac=A.sel * A.n_sel / A.n_an)).astype(float)


def lopo(T, key, feat, err, use):
    """err, use: lists of arrays per target. Projects get equal total weight."""
    X = [feat(t[key]) for t in T]; proj = np.array([t["p"] for t in T]); out, coefs = [None] * len(T), {}
    for p in dict.fromkeys(proj):
        tr = [i for i in range(len(T)) if proj[i] != p]
        Xt = pd.concat([X[i][use[i]] for i in tr]); y = np.concatenate([err[i][use[i]] for i in tr])
        w = np.concatenate([np.full(use[i].sum(), 1 / sum(use[j].sum() for j in tr if proj[j] == proj[i])) for i in tr])
        mu, sd = Xt.mean(), Xt.std().replace(0, 1)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(((Xt - mu) / sd).fillna(0), y, sample_weight=w * len(y) / w.sum())
        coefs[p] = dict(zip(Xt.columns, m.coef_[0]), base=m.intercept_[0])
        for i in range(len(T)):
            if proj[i] == p: out[i] = m.predict_proba(((X[i] - mu) / sd).fillna(0))[:, 1]
    return out, coefs


if __name__ == "__main__":
    tier = sys.argv[1]; T = pickle.load(open(al.BET / f"work/items_{tier}.pkl", "rb")); rep, C = [], []
    for sc in SCEN:
        err = [np.array([a != b for a, b in zip(corrected(t["S"], sc), t["S"].cur)]) for t in T]
        use = [np.ones(len(t["S"]), bool) if sc == "lenient" else (t["S"].seen if sc == "strict" else t["S"].window).to_numpy(bool) for t in T]
        P, co = lopo(T, "S", fs, err, use)
        for t, e, p, u in zip(T, err, P, use):
            t["S"][f"err_{sc}"], t["S"][f"p_{sc}"] = e, p
            y, lc = e[u], -t["S"].conf.fillna(.9).to_numpy()[u]; ok = 0 < y.sum() < len(y); inn = (t["S"].state == "in").to_numpy()[u]
            f = lambda s, m: roc_auc_score(y[m], s[m]) if 0 < y[m].sum() < m.sum() else np.nan
            al_ = np.ones(len(y), bool)
            rep.append(dict(level="study", scenario=sc, project=t["p"], column=t["c"], n=len(y), error_rate=y.mean(), auc_model=f(p[u], al_), auc_lowconf=f(lc, al_),
                            auc_model_in=f(p[u], inn), auc_lowconf_in=f(lc, inn), auc_infl_in=f(t["S"].infl.to_numpy()[u], inn)))
        C += [dict(level="study", scenario=sc, held_out=p, **c) for p, c in co.items()]
        ea = [((t["A"].truth != t["A"].sel) & (True if sc == "lenient" else t["A"].seen if sc == "strict" else t["A"].window)).to_numpy(bool) for t in T]
        ua = [np.ones(len(t["A"]), bool) if sc == "lenient" else (t["A"].seen if sc == "strict" else t["A"].window).to_numpy(bool) for t in T]
        P, co = lopo(T, "A", fa, ea, ua)
        for t, e, p, u in zip(T, ea, P, ua):
            t["A"][f"err_{sc}"], t["A"][f"p_{sc}"] = e, p; y = e[u]; lc = -t["A"].conf.fillna(.9).to_numpy()[u]
            f = lambda s: roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
            rep.append(dict(level="analysis", scenario=sc, project=t["p"], column=t["c"], n=len(y), error_rate=y.mean(), auc_model=f(p[u]), auc_lowconf=f(lc)))
        C += [dict(level="analysis", scenario=sc, held_out=p, **c) for p, c in co.items()]
    pickle.dump(T, open(al.BET / f"work/scored_{tier}.pkl", "wb"))
    R = pd.DataFrame(rep); R.to_csv(al.BET / f"tables/perror_{tier}.csv", index=False); C = pd.DataFrame(C); C.to_csv(al.BET / f"tables/perror_coefs_{tier}.csv", index=False)
    pj = R.groupby(["level", "scenario", "project"]).mean(numeric_only=True).groupby(level=[0, 1]).mean().round(3); print(pj.to_string())
    print(C[C.scenario == "lenient"].groupby("level").mean(numeric_only=True).T.round(2).to_string())
