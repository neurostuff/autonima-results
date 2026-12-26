"""How often did the stopping statement hold, and what would make it honest? Reads tables/stopping_*.csv -> tables/stopping_summary.csv
Repair: multiply the predicted loss (1 - X) by a factor fitted on the OTHER projects so that 95% of their cases are covered, then test on the held-out one."""
import numpy as np, pandas as pd, auditlib as al
src = open(al.HERE / "06_summary.py").read(); ns = dict(np=np, rng=np.random.default_rng(0), B=10000); exec(src[src.index("def boot("):src.index("def load(")], ns); boot = ns["boot"]; out = []
for sc in ("lenient", "strict"):
    V = pd.read_csv(al.BET / f"tables/stopping_initial_{sc}.csv"); V = V[(V["mode"] != "grid")]
    for mode in ("random20", "influence20"):
        for thin in (1.0, "all"):
            g = V[(V["mode"] == mode) & ((V.thin == 1) if thin == 1.0 else True)].copy()
            for col, lab in (("X_true_rate", "one error rate, known"), ("X_true_strata", "separate rates in/out of map, known"), ("X_bound", "separate 95% bounds from 10+10 random checks")):
                if g[col].isna().all(): continue
                hit = (g.r2_true >= g[col]).astype(float); lo, hi = boot(hit, g.project.tolist()); fit = np.zeros(len(g)); fac = {}
                for p in g.project.unique():
                    o = g[g.project != p]; fac[p] = max(1.0, np.quantile((1 - o.r2_true) / (1 - o[col]).clip(lower=1e-4), .95)); m = (g.project == p).to_numpy(); fit[m] = np.clip(1 - fac[p] * (1 - g[col][m]), 0, 1)
                h2 = (g.r2_true >= fit).astype(float)
                out.append(dict(scenario=sc, audit=mode, errors="real" if thin == 1.0 else "real and thinned", assumption=lab, cases=len(g), covered=hit.mean(), lo=lo, hi=hi, median_X=g[col].median(), median_true=g.r2_true.median(), factor=np.median(list(fac.values())), covered_repaired=h2.mean(), median_X_repaired=np.median(fit), share_vacuous=(fit <= .25).mean()))
            if mode == "random20" and thin == "all": c = g[g.clean == 1]; print(f"{sc}: audits whose 20 random checks were all clean: {len(c)} of {len(g)}; true r2 there: median {c.r2_true.median():.3f}, 5th pct {c.r2_true.quantile(.05):.3f}, min {c.r2_true.min():.3f}; bound median {c.X_bound.median():.3f}, held {(c.r2_true >= c.X_bound).mean():.0%}")
O = pd.DataFrame(out); O.to_csv(al.BET / "tables/stopping_summary.csv", index=False); print(O.round(3).to_string(index=False))
for sc in ("lenient", "strict"):                                    # the exact wording asked for: "even if 1 in 5 of the rest are wrong"
    V = pd.read_csv(al.BET / f"tables/stopping_initial_{sc}.csv"); G = V[V["mode"] == "grid"]; R = V[(V["mode"] == "influence20") & (V.thin == 1)].set_index(["project", "column"])
    for q in (.1, .2, .3):
        x = G[np.isclose(G.q_true, q)].set_index(["project", "column"]).X_true_rate; j = R.join(x.rename("Xq")); ok = j.q_true <= q; h = (j.r2_true >= j.Xq)[ok]
        print(f"{sc}: 'even if {q:.0%} are wrong': true overall rate is at or below that in {ok.sum()} maps; statement held in {h.mean():.0%} of them")
