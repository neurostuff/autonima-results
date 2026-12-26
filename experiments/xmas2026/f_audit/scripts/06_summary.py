"""Turn the audit curves into the headline numbers. python 06_summary.py -> tables/share_*.csv, tables/headline.csv, tables/confidence_check.csv"""
import pickle, itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import auditlib as al
MIN_GAIN, B = 0.02, 10000
rng = np.random.default_rng(0)


def boot(num, projects, den=None):
    """95% interval for sum(num)/sum(den) (den=None: the mean), resampling projects with replacement."""
    num = np.asarray(num, float); den = np.ones(len(num)) if den is None else np.asarray(den, float)
    P = list(dict.fromkeys(projects)); g = np.array([P.index(p) for p in projects])
    C = rng.multinomial(len(P), np.full(len(P), 1 / len(P)), size=B)
    return np.percentile((C @ np.bincount(g, num)) / (C @ np.bincount(g, den)), [2.5, 97.5])


def load(tier, level, sc):
    f = al.BET / f"work/curves_{tier}_{level}_{sc}.pkl"
    return pickle.load(open(f, "rb")) if f.exists() else None


head = []
for tier, level, sc in itertools.product(("initial", "untuned"), ("study", "analysis"), ("lenient", "window", "strict")):
    D = load(tier, level, sc)
    if not D: continue
    rows = [dict(project=k[0], column=k[1], before=r["before"], full=r["full"], n=r["n"], n_err=r["n_err"], strategy=s, k=kk, gain=c[kk] - r["before"], avail=r["full"] - r["before"])
            for k, r in D.items() for s, c in r["curves"].items() for kk in al.KS]
    X = pd.DataFrame(rows); X["share"] = X.gain / X.avail; X.to_csv(al.BET / f"tables/share_{tier}_{level}_{sc}.csv", index=False)
    one = X.drop_duplicates(["project", "column"]); av = one.avail.to_numpy(); lo, hi = boot(av, one.project.tolist())
    ok = one[one.avail >= MIN_GAIN]
    print(f"\n### {tier} / {level} / {sc}: {len(one)} targets, items median {one.n.median():.0f}, wrong {(one.n_err/one.n).mean():.0%}; r2 {one.before.mean():.3f} -> {one.full.mean():.3f}, "
          f"full-audit gain {av.mean():+.3f} [{lo:+.3f},{hi:+.3f}], negative in {(av<0).sum()}, usable (gain>={MIN_GAIN}) {len(ok)}")
    U = X[X.avail >= MIN_GAIN]
    for k in al.KS:
        W = U[U.k == k].pivot(index=["project", "column"], columns="strategy", values="share"); G = X[X.k == k].pivot(index=["project", "column"], columns="strategy", values="gain")
        pj, pg = W.index.get_level_values(0).tolist(), G.index.get_level_values(0).tolist(); A = one.set_index(["project", "column"]).avail.loc[G.index].to_numpy()
        for s in W.columns:
            v = W[s].to_numpy(); l, h = boot(v, pj); dl = (W[s] - W["lowconf"]).to_numpy(); a, b = boot(dl, pj); df = (W[s] - W["foci"]).to_numpy(); c, d = boot(df, pj)
            pool = np.c_[G[s].to_numpy(), A]; pl, ph = boot(pool[:, 0], pg, pool[:, 1])
            head.append(dict(tier=tier, level=level, scenario=sc, k=k, strategy=s, n_targets=len(v), share=v.mean(), lo=l, hi=h, median_share=np.median(v), minus_lowconf=dl.mean(), mlc_lo=a, mlc_hi=b,
                             minus_foci=df.mean(), mf_lo=c, mf_hi=d, pooled_share=pool[:, 0].sum() / pool[:, 1].sum(), pooled_lo=pl, pooled_hi=ph, mean_gain=G[s].mean(), harmed=(G[s] < -1e-4).mean()))
    H = pd.DataFrame(head); H = H[(H.tier == tier) & (H.level == level) & (H.scenario == sc) & (H.k == 20)].set_index("strategy")
    H = H.loc[[s for s in ("random", "random_in", "lowconf", "lowconf_in", "foci", "foci_x_p", "perr", "infl", "infl_x_p", "greedy", "infl_known_err", "oracle") if s in H.index]]
    print(H[["share", "lo", "hi", "median_share", "minus_lowconf", "mlc_lo", "mlc_hi", "minus_foci", "mf_lo", "mf_hi", "pooled_share", "pooled_lo", "pooled_hi", "mean_gain", "harmed"]].round(3).to_string())
    print("  hits among first 20:", pd.DataFrame([r["hits20"] for r in D.values()]).mean().round(1).to_dict())
pd.DataFrame(head).round(5).to_csv(al.BET / "tables/headline.csv", index=False)

# Is the stated confidence informative about the very decision it was given for? (paper in / out versus the expert list)
C = []
for tier, runs in (("initial", al.INITIAL), ("untuned", al.UNTUNED)):
    for p, r in runs.items():
        d = pickle.load(open(al.BET / f"work/dec_{p}__{r}.pkl", "rb"))["studies"]
        for who in ("all", "included", "excluded", "expert-seen only"):
            s = [x for x in d.values() if x["conf"] is not None and (who == "all" or (who == "included" and x["included"]) or (who == "excluded" and not x["included"]) or (who[:6] == "expert" and (x["in_gold"] or x["listed"] or x["pool"])))]
            e = np.array([x["included"] != (x["in_gold"] or x["listed"]) for x in s]); c = np.array([x["conf"] for x in s])
            if 0 < e.sum() < len(e): C.append(dict(tier=tier, project=p, decisions=who, n=len(e), error_rate=e.mean(), auc_low_confidence=roc_auc_score(e, -c), err_conf_ge_95=e[c >= .95].mean(), err_conf_lt_90=e[c < .9].mean()))
C = pd.DataFrame(C); C.to_csv(al.BET / "tables/confidence_check.csv", index=False)
print("\nDoes low full-text confidence flag wrong full-text decisions? (AUC, 0.5 = useless)")
for (t, w), g in C.groupby(["tier", "decisions"]):
    l, h = boot(g.auc_low_confidence.to_numpy(), g.project.tolist()); print(f"  {t:8s} {w:17s} AUC {g.auc_low_confidence.mean():.2f} [{l:.2f},{h:.2f}] | error rate {g.error_rate.mean():.2f}; at conf>=.95 {g.err_conf_ge_95.mean():.2f}, at conf<.90 {g.err_conf_lt_90.mean():.2f}")
