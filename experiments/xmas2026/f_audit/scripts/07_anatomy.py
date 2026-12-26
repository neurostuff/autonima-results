"""Why does influence miss? For every wrong decision, what kind of error is it and what is it truly worth? -> tables/anatomy_*.csv"""
import pickle, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import auditlib as al
from common_load import load_run
tier = sys.argv[1]; T = pickle.load(open(al.BET / f"work/scored_{tier}.pkl", "rb")); runs = {}; E, R = [], []
for t in T:
    if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
    b = runs[t["p"]]["bank"]; st = al.State(b, t["rows"], t["ref"]); r0 = st.r2_ref(); S = t["S"]
    gmin = min(k for i, k in b.index.items() if i.startswith("g:"))
    A = [tr - c for c, tr in zip(S.cur, S.truth)]; D = [c - tr for c, tr in zip(S.cur, S.truth)]
    U = lambda L: set().union(*L) if len(L) else set()
    f = lambda add, drop: al.State(b, (st.rows - drop) | add, t["ref"]).r2_ref()
    full = f(U(A), U(D)); rm = f(set(), U(D)); ad = f(U(A), set()); own = f({k for k in U(A) if k < gmin}, set()); rmk = f(set(), U([d for d, g in zip(D, S.in_gold) if g])); rmn = f(set(), U([d for d, g in zip(D, S.in_gold) if not g]))
    R.append(dict(project=t["p"], column=t["c"], before=r0, full=full, removals_only=rm, additions_only=ad, additions_pipeline_coords=own, removals_expert_papers=rmk, removals_other_papers=rmn, n_drop=len(U(D)), n_add=len(U(A)), n_add_expert_coords=len({k for k in U(A) if k >= gmin})))
    for i, (a, d) in enumerate(zip(A, D)):
        if not a and not d: continue
        s = S.iloc[i]; se, re_ = st.what_if(a, d, True)
        E.append(dict(project=t["p"], column=t["c"], pmid=s.pmid, state=s.state, in_gold=s.in_gold, kind="remove" if not a else "add" if not d else "swap", expert_coords=any(k >= gmin for k in a), n_add=len(a), n_drop=len(d),
                      gain=re_ - r0, true_change=1 - se, infl=s.infl, foci=s.foci, p=s.p_lenient, conf=s.conf, foci_added=sum(b.prop[k] for k in a), rank_infl=int((S.infl > s.infl).sum()) + 1, n=len(S)))
E, R = pd.DataFrame(E), pd.DataFrame(R); E.to_csv(al.BET / f"tables/anatomy_errors_{tier}.csv", index=False); R.to_csv(al.BET / f"tables/anatomy_targets_{tier}.csv", index=False)
print(R.round(3).to_string()); m = R.groupby("project").mean(numeric_only=True).mean(); print("\nproject-mean gain: full %+.3f, removals only %+.3f (expert papers %+.3f, other papers %+.3f), additions only %+.3f, of which pipeline coords %+.3f" % (m.full - m.before, m.removals_only - m.before, m.removals_expert_papers - m.before, m.removals_other_papers - m.before, m.additions_only - m.before, m.additions_pipeline_coords - m.before))
E["pos"] = E.gain.clip(lower=0); E["neg"] = E.gain.clip(upper=0)
print("\nby kind of error"); print(E.groupby(["kind", "in_gold", "expert_coords"]).agg(n=("gain", "size"), helps=("gain", lambda x: (x > 0).mean()), mean_gain=("gain", "mean"), sum_pos=("pos", "sum"), sum_neg=("neg", "sum"), true_change=("true_change", "mean"), infl=("infl", "mean")).round(4).to_string())
top = E.sort_values("gain", ascending=False).groupby(["project", "column"]).head(20); print("\n20 most valuable single corrections per target:"); print(top.groupby("kind").agg(n=("gain", "size"), sum_gain=("gain", "sum"), in_gold=("in_gold", "mean"), expert_coords=("expert_coords", "mean"), median_rank_by_influence=("rank_infl", "median")).round(3).to_string()); print(top.state.value_counts().to_dict())
print("\nSpearman within target (mean): influence vs |true change| %.2f, vs true gain %.2f; foci vs influence %.2f" % tuple(np.nanmean([[spearmanr(g.infl, g.true_change)[0], spearmanr(g.infl, g.gain)[0], spearmanr(g.infl, g.foci, nan_policy="omit")[0]] for _, g in E.groupby(["project", "column"]) if len(g) > 5], 0)))
