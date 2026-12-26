"""Cheap sensitivities of the pooled score, computed from tables/ceiling.csv (no refits)."""
import json
import numpy as np, pandas as pd
import core as c
D = pd.read_csv(c.BET / "tables/ceiling.csv"); k, a, nE, nP, th = (D[x].astype(float) for x in ("shared", "added", "n_expert", "n_pipeline", "theta"))
# (1) the ceiling given the papers actually shared: replace the expected covariance of k random expert papers with the full
# expert map by the one observed for the pipeline's own shared papers (expert coding)
ve, vs = th + 1 / nE, th + 1 / k
cse = np.sqrt(D.r2_expertS_vs_E * vs * ve)
Cact = ((k * cse + a * th) / nP / np.sqrt((th + 1 / nP) * ve)).clip(upper=1) ** 2
out = dict(NP=D.r2_obs.mean() / D.C.mean(), NP_given_actual_shared_papers=D.r2_obs.mean() / Cact.mean(), mean_C_given_actual_shared_papers=Cact.mean(),
           NP_without_ptsd=D.r2_obs[D.project != "vbm_of_ptsd"].mean() / D.C[D.project != "vbm_of_ptsd"].mean(),
           NP_functional_only=D.r2_obs[~D.project.str.startswith("vbm")].mean() / D.C[~D.project.str.startswith("vbm")].mean(),
           NP_targets_with_50_or_more_expert_papers=D.r2_obs[D.n_expert >= 50].mean() / D.C[D.n_expert >= 50].mean(), n_targets_50_or_more=int((D.n_expert >= 50).sum()),
           NP_targets_below_50=D.r2_obs[D.n_expert < 50].mean() / D.C[D.n_expert < 50].mean(),
           NP_if_overlap_had_been_75pct=D.r2_obs.mean() / np.mean([c.model_r(t, n, n, .75 * n) ** 2 for t, n in zip(th, nE)]),
           spearman_r2obs_vs_C=D[["r2_obs", "C"]].corr("spearman").iloc[0, 1], spearman_r2obs_vs_overlap=D[["r2_obs", "f"]].corr("spearman").iloc[0, 1], spearman_r2obs_vs_n=D[["r2_obs", "n_expert"]].corr("spearman").iloc[0, 1],
           pearson_r2obs_vs_C=D[["r2_obs", "C"]].corr().iloc[0, 1])
# how much of the target-to-target spread in r2 the expert set's own reproducibility predicts (no pipeline input), 95% interval over projects
rng = np.random.default_rng(c.PY_SEED); G = [d for _, d in D.groupby("project")]
for name, x in (("indep", "C_same_size_indep"), ("ceiling", "C")):
    v = lambda d: d[["r2_obs", x]].corr().iloc[0, 1]
    b = [v(pd.concat([G[i] for i in rng.integers(0, len(G), len(G))])) for _ in range(2000)]
    out[f"pearson_r2obs_vs_{name}"], out[f"pearson_{name}_lo"], out[f"pearson_{name}_hi"] = v(D), *np.nanpercentile(b, [2.5, 97.5])
    out[f"spearman_{name}"] = D[["r2_obs", x]].corr("spearman").iloc[0, 1]
F = D[~D.project.str.startswith("vbm")]; out["pearson_indep_functional_only"] = F[["r2_obs", "C_same_size_indep"]].corr().iloc[0, 1]
def ci(den):
    e = D.se_logNP.to_numpy(); o = D.r2_obs.to_numpy(); den = np.asarray(den, float); ix = [np.where(D.project == p)[0] for p in D.project.unique()]; b = []
    for _ in range(5000):
        pk = [ix[i] for i in rng.integers(0, len(ix), len(ix))]; b.append(np.concatenate([o[i] for i in pk]).mean() / np.concatenate([den[i] * np.exp(rng.standard_normal() * e[i]) for i in pk]).mean())
    return np.percentile(b, [2.5, 97.5])
c75 = [c.model_r(t, n, n, .75 * n) ** 2 for t, n in zip(th, nE)]
for name, den in (("NP_given_actual_shared_papers", Cact), ("NP_if_overlap_had_been_75pct", c75)): out[name + "_lo"], out[name + "_hi"] = ci(den)
out = {x: round(float(y), 3) for x, y in out.items()}
print(json.dumps(out, indent=1)); (c.BET / "tables/sensitivity.json").write_text(json.dumps(out, indent=1))
