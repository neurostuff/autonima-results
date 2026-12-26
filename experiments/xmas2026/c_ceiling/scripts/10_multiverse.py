"""Multiverse over defensible runs. For each target: share of runs in which each voxel is significant (q < .05), and how
much of the expert's significant area is robust (>= 90% of runs) or fragile (< 50%).

Included: end-to-end runs that start from their own search. Excluded, with reasons, in EXCLUDED."""
import json, sys
import numpy as np, pandas as pd
import core as c, fastmkda as fm

RUNS = {
    "cue_reactivity": ["v1", "v2", "v3", "v4", "v5", "v6", "v6-ns-search", "v6-ns-rec", "v6-ns-rec-comb", "v6-ns-rec-comb-ft", "v6-ns-rec-global"],
    "decision_making": ["v1", "v2", "v3", "v4", "v5", "v3-ns-search", "v3-ns-rec", "v3-ns-rec-comb", "v3-ns-rec-global"],
    "emotion_regulation_2022": ["v2", "v4", "v4-ns-search", "v4-ns-rec", "v4-ns-rec-comb", "v4-ns-rec-comb-noabs", "v4-ns-rec-global"],
    "executive_function": ["v1", "v2", "v3", "v3-ns-search", "v3-ns-rec", "v3-ns-rec-comb", "v3-ns-rec-comb-ft", "v3-ns-rec-global"],
    "problem_solving": ["v1", "v2", "v2-ns-search", "v2-ns-rec", "v2-ns-rec-comb", "v2-ns-rec-global"],
    "social": ["v2", "v3", "v4", "v3-ns-search", "v3-ns-rec", "v3-ns-rec-comb", "v3-ns-rec-comb-ft", "v3-ns-rec-global"],
    "vbm_of_ptsd": ["v1", "v2", "v1-ns-search", "v1-ns-rec", "v1-ns-rec-comb", "v1-ns-rec-comb-noabs", "v1-ns-rec-global"],
    "vbm_of_substance_use": ["v1", "v2", "v3", "v2-ns-search", "v2-ns-rec", "v2-ns-rec-comb", "v2-ns-rec-global"],
}
TUNED = {"cue_reactivity": ["v5", "v6"], "decision_making": ["v3", "v4", "v5"], "emotion_regulation_2022": ["v4"], "executive_function": ["v2", "v3"], "problem_solving": ["v2"],
         "social": ["v4"], "vbm_of_ptsd": ["v2"], "vbm_of_substance_use": ["v3"]}
EXCLUDED = {"*-annotation-only": "given the expert's own paper list; study choice is not independent", "*-allstudies": "screens the original authors' candidate pool, which contains every expert paper",
            "v1-2010": "archived: same configuration as v1 with a search window that cannot reach the expert set", "baselines/*": "search only, no selection: not a specification of the review",
            "e2e_retest/*": "replicate studysets are gitignored and not on this machine; only their drift summaries are"}
rows, sim, store = [], [], {}
for p, t in c.targets():
    col = c.mapping(p)[t]; g, _, an, _ = c.gold(p); fe = g.fit(fm.load_annotation_ids(an, t)); ex = fe.z_fdr > 1.96
    maps, zs, used = [], [], []
    for run in RUNS[p]:
        try: lib, _, pan = c.pipeline(p, run)
        except FileNotFoundError: continue
        ids = lib.valid(fm.load_annotation_ids(pan, col))
        if len(ids) < 3: print("too few analyses", p, t, run, len(ids)); continue
        f = lib.fit(ids); maps.append(f.z_fdr > 1.96); zs.append(f.z); used.append(run)
        sim.append(dict(project=p, target=t, run=run, n_exp=f.n, r2_expert=round(fm.r2(f.z, fe.z), 4), dice_expert=round(fm.dice(f.z_fdr, fe.z_fdr), 4), sig_voxels=int(maps[-1].sum())))
    M = np.array(maps); share = M.mean(0); store[p, t] = share
    keep = np.array([r not in TUNED[p] and not (r.split("-ns-")[0] in TUNED[p]) for r in used]); shu = M[keep].mean(0) if keep.sum() >= 3 else None
    fam = np.array(["ns-rec" if "-ns-rec" in r else "ns-search" if "ns-search" in r else r for r in used])  # -ns-rec variants share search and coordinates: one vote
    shf = np.mean([M[fam == f].mean(0) for f in dict.fromkeys(fam)], 0)
    rr = np.corrcoef(np.array(zs)) ** 2; iu = np.triu_indices(len(used), 1)
    ne = max(int(ex.sum()), 1)
    rows.append(dict(project=p, target=t, n_runs=len(used), expert_sig=int(ex.sum()), robust=((share >= .9) & ex).sum() / ne, middle=((share >= .5) & (share < .9) & ex).sum() / ne, fragile=((share < .5) & ex).sum() / ne,
                     never=((share == 0) & ex).sum() / ne, robust_not_expert_vs_robust=((share >= .9) & ~ex).sum() / max((share >= .9).sum(), 1), robust_voxels=int((share >= .9).sum()), run_vs_run_r2=rr[iu].mean(),
                     run_vs_expert_r2=np.mean([s["r2_expert"] for s in sim if s["project"] == p and s["target"] == t]), n_runs_untuned=int(keep.sum()), robust_untuned=((shu >= .9) & ex).sum() / ne if shu is not None else np.nan, fragile_untuned=((shu < .5) & ex).sum() / ne if shu is not None else np.nan,
                     n_families=len(set(fam)), robust_one_vote_per_family=((shf >= .9) & ex).sum() / ne, fragile_one_vote_per_family=((shf < .5) & ex).sum() / ne))
    r = rows[-1]; print(p[:12], t[:20].ljust(20), len(used), "expert sig", r["expert_sig"], "robust %.2f mid %.2f fragile %.2f never %.2f | robust not expert %.2f | run-run r2 %.2f run-expert %.2f" % (r["robust"], r["middle"], r["fragile"], r["never"], r["robust_not_expert_vs_robust"], r["run_vs_run_r2"], r["run_vs_expert_r2"]), flush=True)
    np.savez_compressed(c.BET / f"work/multiverse_{p}__{t}.npz", share=share.astype(np.float32), expert=ex)
D = pd.DataFrame(rows).round(4); D.to_csv(c.BET / "tables/multiverse.csv", index=False); pd.DataFrame(sim).to_csv(c.BET / "tables/multiverse_runs.csv", index=False)
(c.BET / "tables/multiverse_run_list.json").write_text(json.dumps(dict(included=RUNS, benchmark_tuned=TUNED, excluded=EXCLUDED), indent=1))
W = D[D.expert_sig > 0]
print("targets with an expert map", len(W), "mean robust %.3f mid %.3f fragile %.3f never %.3f; voxel-pooled robust %.3f fragile %.3f" % (W.robust.mean(), W.middle.mean(), W.fragile.mean(), W.never.mean(), (W.robust * W.expert_sig).sum() / W.expert_sig.sum(), (W.fragile * W.expert_sig).sum() / W.expert_sig.sum()))

P = W.groupby("project")[["robust", "middle", "fragile", "never", "robust_untuned", "fragile_untuned", "robust_one_vote_per_family", "fragile_one_vote_per_family", "robust_not_expert_vs_robust", "run_vs_run_r2", "run_vs_expert_r2"]].mean()
rng = np.random.default_rng(c.PY_SEED); cols = list(P.columns); G = [d[cols].to_numpy(float) for _, d in W.groupby("project")]
bs = np.array([np.nanmean(np.vstack([G[i] for i in rng.integers(0, len(G), len(G))]), 0) for _ in range(5000)]); lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
summ = {x: dict(mean=round(float(W[x].mean()), 3), ci95=[round(float(a), 3), round(float(b), 3)]) for x, a, b in zip(cols, lo, hi)}
summ["n_targets"], summ["runs_per_target"] = len(W), [int(W.n_runs.min()), int(W.n_runs.max())]
(c.BET / "tables/multiverse_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ)); print(P.round(3).to_string())
