"""Pooled numbers with intervals. Projects are the resampling unit (targets of one project share papers and runs);
each target's ceiling is also perturbed by its delete-a-group jackknife error, fully correlated within a project."""
import json
import numpy as np, pandas as pd
from scipy.stats import norm
import core as c

d = pd.read_csv(c.BET / "work/ceiling_0.csv"); chk = pd.read_csv(c.BET / "tables/check_design.csv")
B, rng = 20000, np.random.default_rng(c.PY_SEED)
projs = sorted(d.project.unique()); idx = {p: np.where(d.project == p)[0] for p in projs}


def boot(fn, noise=True, df=d, ps=projs, ix=idx):
    out = []
    for _ in range(B):
        pick = rng.integers(len(ps), size=len(ps)); I = np.concatenate([ix[ps[j]] for j in pick])
        e = np.concatenate([np.full(len(ix[ps[j]]), rng.standard_normal()) for j in pick]) if noise else np.zeros(len(I))
        out.append(fn(df.iloc[I], e) if False else fn(I, e))
    return [round(float(x), 3) for x in np.nanpercentile(out, [2.5, 97.5])]


A = {k: d[k].to_numpy() for k in d.columns if d[k].dtype != object}
ratio = lambda num, den, se="se_logNP": (lambda I, e: A[num][I].mean() / (A[den][I] * np.exp(e * A[se][I])).mean())
one = np.zeros(1)
P = {}


def add(name, fn, noise=True):
    P[name] = dict(value=round(float(fn(np.arange(len(d)), np.zeros(len(d)))), 3), ci95=boot(fn, noise))


mean = lambda k: (lambda I, e: np.nanmean(A[k][I]))
for k in ("r2_obs", "C", "C_k0", "C_same_size_indep", "C_bootstrap_upper", "C_foreign_lower", "r2_wrong_target", "r2_expertS_plus_added", "f"): add("mean_" + k, mean(k), False)
add("NP_pooled", ratio("r2_obs", "C"))
add("NP_vs_ceiling_k0", ratio("r2_obs", "C_k0")); add("NP_vs_bootstrap_ceiling", ratio("r2_obs", "C_bootstrap_upper")); add("NP_vs_pipeline_noise_ceiling", ratio("r2_obs", "C_pipeline_noise"))
add("NP_if_shared_papers_were_coded_as_the_experts_did", ratio("r2_expertS_plus_added", "C"))
add("NP_wrong_target", ratio("r2_wrong_target", "C_same_size_indep"))
add("NP_in_r_units", lambda I, e: np.sqrt(A["r2_obs"][I]).mean() / np.sqrt(A["C"][I] * np.exp(e * A["se_logNP"][I])).mean())
add("NP_median_over_targets", lambda I, e: np.median(A["NP"][I] * np.exp(-e * A["se_logNP"][I])))
add("share_of_gap_to_1_due_to_ceiling", lambda I, e: (1 - A["C"][I]).mean() / (1 - A["r2_obs"][I]).mean(), False)
add("share_of_gap_coding_of_shared_papers", lambda I, e: (A["r2_expertS_plus_added"][I] - A["r2_obs"][I]).mean() / (1 - A["r2_obs"][I]).mean(), False)
add("share_of_gap_added_papers", lambda I, e: (A["C"][I] - A["r2_expertS_plus_added"][I]).mean() / (1 - A["r2_obs"][I]).mean(), False)
add("floor_corrected_NP", lambda I, e: (A["r2_obs"][I] - A["r2_wrong_target"][I]).mean() / (A["C"][I] * np.exp(e * A["se_logNP"][I]) - A["r2_wrong_target"][I]).mean())
add("closeness_to_expert_literature_pipeline", mean("pipe_to_truth"), False); add("closeness_to_expert_literature_expert_map", mean("expert_to_truth"), False)
fm_ = np.array([not p.startswith("vbm") for p in d.project])
add("closeness_ratio_pipeline_over_expert", lambda I, e: (A["pipe_to_truth"][I]).mean() / (A["expert_to_truth"][I]).mean())
add("closeness_ratio_functional_only", lambda I, e: A["pipe_to_truth"][I][fm_[I]].mean() / A["expert_to_truth"][I][fm_[I]].mean() if fm_[I].any() else np.nan)
add("NP_added_papers_only", lambda I, e: np.nansum(A["r2_added_only"][I]) / np.nansum(np.where(np.isnan(A["r2_added_only"][I]), np.nan, A["C_added_only"][I])), False)
add("true_r_added_vs_expert_literature", mean("true_r_added"), False)
P["leave_one_project_out_NP"] = {p: round(float(A["r2_obs"][d.project != p].mean() / A["C"][d.project != p].mean()), 3) for p in projs}
P["project_NP"] = {p: round(float(A["r2_obs"][d.project == p].mean() / A["C"][d.project == p].mean()), 3) for p in projs}
P["n_targets_ceiling_above_0.9"] = int((d.C > .9).sum())

# where does the observed r2 fall among single replicate reviews? spread from the scaled design (conservative: smaller sets spread more)
m = chk[chk.contamination == 0].set_index(["project", "target"]).loc[list(zip(d.project, d.target))].reset_index()
r_ = np.sqrt(m.r2_direct); sdz = (m.r2_sd / (2 * r_)) / (1 - m.r2_direct); se = np.sqrt(d.C) * d.se_logNP / 2 / (1 - d.C)
d["z_vs_replicates"] = ((np.arctanh(np.sqrt(d.r2_obs)) - np.arctanh(np.sqrt(d.C))) / np.sqrt(sdz.to_numpy() ** 2)).round(2)
d["percentile_among_replicates"] = norm.cdf(d.z_vs_replicates).round(3)
P["n_targets_below_5th_percentile_of_replicates"] = int((d.percentile_among_replicates < .05).sum()); P["n_targets_above_median"] = int((d.percentile_among_replicates > .5).sum())
P["n_targets_NP_not_distinguishable_from_1"] = int((np.abs(np.log(d.NP)) < 1.96 * d.se_logNP).sum())
# contamination equivalent
q = chk.groupby("contamination").agg(x=("r2_direct", "mean")).x; rel = q / q.iloc[0]
P["contamination_curve_scaled_design"] = {str(k): round(float(v), 3) for k, v in rel.items()}
P["irrelevant_share_of_added_papers_giving_observed_NP"] = round(float(np.interp(-P["NP_pooled"]["value"], -rel.values, rel.index.values)), 2)
P["synthetic_second_team_NP"] = round(float(chk[chk.contamination == 0].r2_direct.mean() / chk[chk.contamination == 0].r2_model.mean()), 3)
mq = pd.read_csv(c.BET / "tables/check_masquerade.csv"); P["extrapolation_check"] = dict(cells=len(mq), mae=round(float((mq.r2_pred - mq.r2_true).abs().mean()), 4), bias=round(float((mq.r2_pred - mq.r2_true).mean()), 4), max_abs=round(float((mq.r2_pred - mq.r2_true).abs().max()), 3))
# ceiling as a function of the overlap fraction
cur = []
for f in np.arange(0, 1.001, .05):
    for lab, n2 in (("same size as the expert set", d.n_expert), ("size of the pipeline set", d.n_pipeline)):
        k = np.minimum(f * d.n_expert, n2); v = c.model_r(d.theta, d.n_expert, n2, k) ** 2
        cur.append(dict(f=round(f, 2), n2=lab, mean=v.mean(), median=v.median(), q25=v.quantile(.25), q75=v.quantile(.75)))
pd.DataFrame(cur).round(4).to_csv(c.BET / "tables/ceiling_vs_overlap.csv", index=False)
d.to_csv(c.BET / "tables/ceiling.csv", index=False)
(c.BET / "tables/pooled.json").write_text(json.dumps(P, indent=1)); print(json.dumps(P, indent=1))
print(pd.DataFrame(cur)[lambda x: x.f.isin([0, .25, .5, .75, 1])].round(3).to_string())
