"""(1) Does the omission story hold for the thresholded map (Dice, z_fdr > 1.96)? (2) Gain per hour of checking. -> tables/dice_<tier>.csv, tables/effort_<tier>.csv. Run 06_summary.py first."""
import pickle, sys
import numpy as np, pandas as pd, auditlib as al, fastmkda as fm
from common_load import load_run
src = open(al.HERE / "06_summary.py").read(); ns = dict(np=np, rng=np.random.default_rng(0), B=10000); exec(src[src.index("def boot("):src.index("def load(")], ns); boot = ns["boot"]
tier = sys.argv[1]; T = pickle.load(open(al.BET / f"work/scored_{tier}.pkl", "rb")); runs, out = {}, []
for t in T:
    if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
    run = runs[t["p"]]; b, S = run["bank"], t["S"]; gids = [a for a, m in run["dec"]["member"].items() if t["g"] in m]; ref = run["gold"].fit(gids).z_fdr
    def d(R):
        s = al.State(b, R); p = np.clip(np.cumsum(s.pmf[::-1])[::-1], al.TINY, 1)[s.count]; return fm.dice(np.clip(fm.norm.isf(fm.bh(p) / 2), 0, None), ref)
    U = lambda L: set().union(*L); A = [a - c for c, a in zip(S.cur, S.truth)]; D = [c - a for c, a in zip(S.cur, S.truth)]; o = np.argsort(-(S.infl * S.p_lenient).to_numpy())[:20]; of = np.argsort(-S.foci.fillna(0).to_numpy(), kind="stable")[:20]
    f = lambda ix: (t["rows"] - U([D[i] for i in ix])) | U([A[i] for i in ix])
    out.append(dict(project=t["p"], column=t["c"], before=d(t["rows"]), full=d(f(range(len(S)))), removals_only=d(t["rows"] - U(D)), additions_only=d(t["rows"] | U(A)), infl_x_p_20=d(f(o)), foci_20=d(f(of))))
X = pd.DataFrame(out); X.to_csv(al.BET / f"tables/dice_{tier}.csv", index=False); print("Dice before %.3f" % X.before.mean())
for c in X.columns[3:]: v = (X[c] - X.before).fillna(0); l, h = boot(v, X.project.tolist()); print(f"  {c:15s} {v.mean():+.3f} [{l:+.3f},{h:+.3f}]")
# effort: minutes per check are ASSUMPTIONS (open the paper, find the contrasts: 6 min; read one label, caption and reason: 1 min); sensitivity x0.5-2 on the ratio
E_ = []
for lev, best, mins in (("study", ["infl_x_p", "foci", "random_in", "lowconf"], 6), ("analysis", ["infl", "foci", "infl_x_p", "random_in", "lowconf"], 1)):
    f = al.BET / f"tables/share_{tier}_{lev}_lenient.csv"
    if not f.exists(): print("no", f.name, "(not simulated for this tier)"); continue
    Y = pd.read_csv(f)
    for s in best:
        for k in al.KS: g = Y[(Y.strategy == s) & (Y.k == k)]; l, h = boot(g.gain, g.project.tolist()); E_.append(dict(level=lev, strategy=s, k=k, minutes=k * mins, r2_gain=g.gain.mean(), lo=l, hi=h, gain_per_hour=60 * g.gain.mean() / (k * mins)))
E_ = pd.DataFrame(E_); E_.to_csv(al.BET / f"tables/effort_{tier}.csv", index=False); print(E_.round(3).to_string(index=False))
