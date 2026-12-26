"""Is the headline carried by small maps or one project? -> tables/robustness.csv"""
import pickle, numpy as np, pandas as pd, auditlib as al
src = open(al.HERE / "06_summary.py").read(); ns = dict(np=np, rng=np.random.default_rng(0), B=10000); exec(src[src.index("def boot("):src.index("def load(")], ns); boot = ns["boot"]; out = []
for tier, sc in (("initial", "lenient"), ("initial", "strict"), ("untuned", "lenient"), ("untuned", "strict")):
    f = al.BET / f"work/curves_{tier}_study_{sc}.pkl"
    if not f.exists(): continue
    D = pickle.load(open(f, "rb")); X = pd.DataFrame([dict(project=k[0], column=k[1], n_in=r["n_in"], n=r["n"], avail=r["full"] - r["before"], **{s: (c[20] - r["before"]) / (r["full"] - r["before"]) for s, c in r["curves"].items()}) for k, r in D.items()]); X = X[X.avail >= .02]
    if sc == "lenient": print(X[["project", "column", "n_in", "avail", "random", "random_in", "lowconf", "foci", "infl", "infl_x_p", "oracle"]].sort_values("n_in").round(2).to_string(index=False))
    def rep(lab, Y):
        if Y.project.nunique() < 2: return
        p = Y.project.tolist(); r = dict(tier=tier, scenario=sc, subset=lab, targets=len(Y), projects=Y.project.nunique(), share=Y.infl_x_p.mean(), share_foci=Y.foci.mean())
        for a, pre in (("infl_x_p", ""), ("foci", "FOCI_")):
            for b in ("random", "random_in", "lowconf", "foci"):
                if a == b: continue
                d = Y[a] - Y[b]; r[f"{pre}minus_{b}"] = d.mean(); r[f"{pre}{b}_lo"], r[f"{pre}{b}_hi"] = boot(d, p)
        out.append(r)
    rep("all", X); rep("maps of <=40 studies", X[X.n_in <= 40]); rep("maps of >40 studies", X[X.n_in > 40])
    for q in X.project.unique(): rep(f"without {q}", X[X.project != q])
R = pd.DataFrame(out); R.to_csv(al.BET / "tables/robustness.csv", index=False); 
for r in R.to_dict("records"):
    if r["subset"][:7] != "without": print(f"{r['tier']:8s}{r['scenario']:8s}{r['subset']:22s} n={r['targets']:2d}/{r['projects']} infl_x_p {r['share']:.3f} foci {r['share_foci']:.3f} | infl_x_p-foci {r['minus_foci']:+.3f} [{r['foci_lo']:+.3f},{r['foci_hi']:+.3f}] | foci-lowconf {r['FOCI_minus_lowconf']:+.3f} [{r['FOCI_lowconf_lo']:+.3f},{r['FOCI_lowconf_hi']:+.3f}] | foci-random {r['FOCI_minus_random']:+.3f} [{r['FOCI_random_lo']:+.3f},{r['FOCI_random_hi']:+.3f}] | foci-random_in {r['FOCI_minus_random_in']:+.3f} [{r['FOCI_random_in_lo']:+.3f},{r['FOCI_random_in_hi']:+.3f}] | infl_x_p-random_in {r['minus_random_in']:+.3f} [{r['random_in_lo']:+.3f},{r['random_in_hi']:+.3f}]")
