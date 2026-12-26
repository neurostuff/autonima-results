"""Pool the other arms (earlier configurations, search-only baselines) the way 11_pool.py pools the main one, on the targets each arm covers, next to
the main arm on the same targets. Also: contamination that would give the observed NP, by where NP sits in its interval; replicate percentiles
that include the ceiling's own error."""
import json
import numpy as np, pandas as pd
from scipy.stats import norm
import core as c
D = pd.read_csv(c.BET / "tables/ceiling.csv"); A = pd.concat([pd.read_csv(f) for f in sorted((c.BET / "work").glob("arms_*.csv"))]); A.to_csv(c.BET / "tables/arms.csv", index=False)
rng = np.random.default_rng(c.PY_SEED); out = {}
def npci(d, col="r2_obs"):
    G = [g[[col, "C", "se_logNP"]].to_numpy(float) for _, g in d.groupby("project")]; b = []
    for _ in range(5000):
        S = [G[i] for i in rng.integers(0, len(G), len(G))]; b.append(np.concatenate([g[:, 0] for g in S]).mean() / np.concatenate([g[:, 1] * np.exp(rng.standard_normal() * g[:, 2]) for g in S]).mean())
    return dict(NP=round(d[col].mean() / d.C.mean(), 3), ci95=np.percentile(b, [2.5, 97.5]).round(3).tolist(), n=len(d), r2=round(d[col].mean(), 3), C=round(d.C.mean(), 3))
for arm, a in A.groupby("arm"):
    m = D.merge(a[["project", "target"]], on=["project", "target"]); out[arm] = npci(a); out[arm]["main_arm_same_targets"] = npci(m)
    x = a.merge(D[["project", "target", "r2_obs", "C"]], on=["project", "target"], suffixes=("", "_main")); G = [g[["r2_obs", "C", "r2_obs_main", "C_main"]].to_numpy(float) for _, g in x.groupby("project")]
    w = lambda v: np.array([v[:, 2].mean() / v[:, 3].mean() - v[:, 0].mean() / v[:, 1].mean(), (v[:, 2] - v[:, 0]).mean(), (v[:, 3] - v[:, 1]).mean()])     # main minus arm: NP, r2, ceiling
    b = np.array([w(np.vstack([G[i] for i in rng.integers(0, len(G), len(G))])) for _ in range(5000)]); pt = w(np.vstack(G))
    out[arm]["main_minus_arm"] = {n: [round(float(q), 3) for q in (pt[i], *np.percentile(b[:, i], [2.5, 97.5]))] for i, n in enumerate(("NP", "r2", "ceiling"))}
    if arm == "baseline":
        e = (a.r2_obs - a.r2_lab).abs(); out[arm]["refit_vs_lab_max_abs"] = round(float(e.max()), 4)
        x = a.merge(D[["project", "target", "NP"]], on=["project", "target"], suffixes=("", "_main")); out[arm]["targets_main_beats_baseline"] = int((x.NP_main > x.NP).sum())
        F = ~a.project.str.startswith("vbm"); out["baseline_functional"] = npci(a[F])
P = json.loads((c.BET / "tables/pooled.json").read_text()); q = P["contamination_curve_scaled_design"]; xs = np.array([float(k) for k in q]); ys = np.array(list(q.values()))
f = lambda v: round(float(np.interp(-v, -ys, xs)), 2)
out["contamination_equivalent"] = {"at NP": f(P["NP_pooled"]["value"]), "at upper bound": f(P["NP_pooled"]["ci95"][1]), "at lower bound": f(P["NP_pooled"]["ci95"][0])}
out["NP_divided_by_synthetic_second_team"] = [round(v / P["synthetic_second_team_NP"], 3) for v in (P["NP_pooled"]["value"], *P["NP_pooled"]["ci95"])]
chk = pd.read_csv(c.BET / "tables/check_design.csv"); m = chk[chk.contamination == 0].set_index(["project", "target"]).loc[list(zip(D.project, D.target))].reset_index()
sd = (m.r2_sd / (2 * np.sqrt(m.r2_direct))) / (1 - m.r2_direct); se = np.sqrt(D.C) * D.se_logNP / 2 / (1 - D.C)
z = (np.arctanh(np.sqrt(D.r2_obs)) - np.arctanh(np.sqrt(D.C))) / np.sqrt(sd ** 2 + se ** 2)
out["targets_below_5th_percentile"] = dict(replicate_spread_only=P["n_targets_below_5th_percentile_of_replicates"], with_error_of_the_ceiling_too=int((norm.cdf(z) < .05).sum()), expected_by_chance=1.35, names=[f"{p}:{t}" for p, t, u in zip(D.project, D.target, D.percentile_among_replicates) if u < .05])
(c.BET / "tables/arms_pooled.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
