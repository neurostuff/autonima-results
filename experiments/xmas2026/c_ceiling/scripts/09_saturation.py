"""Saturation. (a) cumulative map in publication-year order vs random order: papers needed for r2 >= .9 to the final map
(and staying there). (b) N50 / N80: papers per review at which two INDEPENDENT reviews agree at r2 .5 / .8, from theta.
(c) is a rule in N any good, against a per-map split-half score? Both judged on real disjoint pairs of expert sets."""
import csv
import numpy as np, pandas as pd
import core as c

yr = {}
al = c.aliases()
for r in csv.DictReader(open(c.BET / "tables/expert_years.csv")):
    yr[r["project"], al.get((r["project"], r["study"]), r["study"])] = float(r["year"]) if r["year"] else np.nan
sh = pd.read_csv(c.BET / "tables/split_half_curve.csv"); theta = {(r.project, r.target): r.theta for r in sh[sh.is_half].itertuples()}
x_ = np.sqrt([.5, .8]); need = x_ / (1 - x_)      # n * theta at which (n theta / (1 + n theta))^2 = .5 / .8

rows, curves, sets = [], [], []
for i, (p, t) in enumerate(c.targets()):
    rng = np.random.default_rng(c.PY_SEED + i)
    P = c.Papers(c.gold(p)[0], c.expert_papers(p, t)); n = P.n; th = theta[p, t]
    y = np.array([yr.get((p, s), np.nan) for s in P.keys]); y = np.where(np.isnan(y), np.nanmedian(y), y)
    final = c.fast_z(P.m); grid = np.unique(np.r_[np.arange(5, min(n, 40), 1 if n < 60 else 3), np.linspace(40, n, 25).astype(int) if n > 40 else [], n].astype(int))

    def curve(order):
        cnt = np.zeros(P.m.shape[1]); r = []
        for g in grid: r.append(c.corr(c.zsub(P, order[:g]), final) ** 2)
        return np.array(r)

    def n90(cv):
        bad = np.where(cv < .9)[0]
        return int(grid[0] if len(bad) == 0 else grid[min(bad[-1] + 1, len(grid) - 1)])
    chron = np.array([curve(np.lexsort((rng.random(n), y))) for _ in range(5)]); rand = np.array([curve(rng.permutation(n)) for _ in range(30)])
    nc, nr = np.median([n90(v) for v in chron]), np.array([n90(v) for v in rand])
    ys = np.sort(y)
    rows.append(dict(project=p, target=t, n=n, theta=th, year_first=int(ys[0]), year_last=int(ys[-1]), n90_year_order=int(nc), year_reached=int(ys[int(nc) - 1]), n90_random_median=int(np.median(nr)),
                     n90_random_p05=int(np.quantile(nr, .05)), n90_random_p95=int(np.quantile(nr, .95)), share_of_papers_needed=round(nc / n, 3), n90_model=round(1 / (((th + 1 / n) / .9) - th), 1),
                     N50=round(need[0] / th, 1), N80=round(need[1] / th, 1), r2_independent_same_size=round((n * th / (1 + n * th)) ** 2, 3),
                     foci_per_paper=np.nan, active_share_per_paper=round(float(np.mean([P.m[P.starts[j]:P.starts[j + 1]].max(axis=0).nnz for j in range(n)]) / P.m.shape[1]), 5), exps_per_paper=round(P.m.shape[0] / n, 3)))
    for name, cv in (("year", chron.mean(0)), ("random", rand.mean(0))):
        curves += [dict(project=p, target=t, order=name, n=int(g), r2_to_final=round(float(v), 4)) for g, v in zip(grid, cv)]
    for n0 in (12, 20, 35, 60):
        if 2 * n0 > n: continue
        for d in range(12):
            o = rng.permutation(n); A, B = o[:n0], o[n0:2 * n0]; sub = [rng.permutation(A) for _ in range(15)]; h = n0 // 2
            rr = np.mean([c.corr(c.zsub(P, s[:h]), c.zsub(P, s[h:])) for s in sub]); tt = c.theta_from_r(rr, h, n0 - h)
            sets.append(dict(project=p, target=t, n0=n0, actual_r2=c.corr(c.zsub(P, A), c.zsub(P, B)) ** 2, pred_split_half=(n0 * tt / (1 + n0 * tt)) ** 2))
    r = rows[-1]; print(p[:12], t[:20].ljust(20), {k: r[k] for k in ("n", "n90_year_order", "n90_random_median", "n90_model", "year_reached", "N50", "N80", "r2_independent_same_size")}, flush=True)
D = pd.DataFrame(rows).drop(columns="foci_per_paper"); D.to_csv(c.BET / "tables/saturation.csv", index=False)
pd.DataFrame(curves).to_csv(c.BET / "tables/saturation_curves.csv", index=False)
S = pd.DataFrame(sets)
# rule in N alone: theta = median theta of the OTHER projects
S["pred_n_only"] = [(lambda m: (r.n0 * m / (1 + r.n0 * m)) ** 2)(D[D.project != r.project].theta.median()) for r in S.itertuples()]
S.round(4).to_csv(c.BET / "tables/reliability_prediction.csv", index=False)
g = S.groupby(["project", "target", "n0"]).mean(numeric_only=True).reset_index()
print("N50 median %.0f, IQR %.0f-%.0f, range %.0f-%.0f; within factor 2 of median: %.2f" % (D.N50.median(), D.N50.quantile(.25), D.N50.quantile(.75), D.N50.min(), D.N50.max(), ((D.N50 / D.N50.median()).between(.5, 2)).mean()))
for col in ("pred_split_half", "pred_n_only"): print(col, "MAE %.3f" % (S[col] - S.actual_r2).abs().mean(), "r %.2f" % S[col].corr(S.actual_r2), "cell-mean MAE %.3f" % (g[col] - g.actual_r2).abs().mean())
print(np.corrcoef(np.log(D.theta), np.log(D.active_share_per_paper))[0, 1], "corr log theta vs log coverage")
