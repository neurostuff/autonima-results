"""Is the gain from adding missed analyses circular? Score additions from half B of the expert papers against the map of half A.
python 14_leak_split.py <tier> -> tables/leak_split_<tier>.csv"""
import pickle, sys
import numpy as np, pandas as pd, auditlib as al
from common_load import load_run
src = open(al.HERE / "06_summary.py").read(); ns = dict(np=np, rng=np.random.default_rng(0), B=10000); exec(src[src.index("def boot("):src.index("def load(")], ns); boot = ns["boot"]
tier = sys.argv[1]; rng = np.random.default_rng(5); T = pickle.load(open(al.BET / f"work/scored_{tier}.pkl", "rb")); runs, out = {}, []
for t in T:
    if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
    run = runs[t["p"]]; b, d, S, A = run["bank"], run["dec"], t["S"], t["A"]; name = {k: i for i, k in b.index.items()}
    gids = [a for a, m in d["member"].items() if t["g"] in m and f"g:{a}" in b.index]; paper = {}
    for pm, L in d["gold"].items():
        for a in L: paper.setdefault(a, pm)
    papers = sorted({paper[a] for a in gids}); gold_of = lambda k: name[k][2:] if name[k][0] == "g" else d["match"][name[k][2:]][0]
    miss = sorted(set().union(*[tr - c for c, tr in zip(S.cur, S.truth)])); drop = set().union(*[c - tr for c, tr in zip(S.cur, S.truth)]); uns = np.array(sorted(set(A.k[~A.sel]) - set(miss)))
    if len(papers) < 6 or len(miss) < 2: continue
    for rep in range(10):
        half = set(rng.permutation(papers)[:len(papers) // 2]); ref = al.State(b, [b.index[f"g:{a}"] for a in gids if paper[a] in half]).zmap()
        mA = [k for k in miss if paper[gold_of(k)] in half]; mB = [k for k in miss if paper[gold_of(k)] not in half]; f = lambda R: al.State(b, R, ref).r2_ref(); r0 = f(t["rows"]); rd = lambda n: set(rng.choice(uns, min(n, len(uns)), replace=False).tolist())
        out.append(dict(project=t["p"], column=t["c"], rep=rep, nA=len(mA), nB=len(mB), before=r0, add_A=f(t["rows"] | set(mA)) - r0, add_B=f(t["rows"] | set(mB)) - r0, add_random=f(t["rows"] | rd(len(mB))) - r0, drop_wrong=f(t["rows"] - drop) - r0, drop_wrong_add_B=f((t["rows"] - drop) | set(mB)) - r0))
X = pd.DataFrame(out).groupby(["project", "column"], as_index=False).mean(numeric_only=True); X.to_csv(al.BET / f"tables/leak_split_{tier}.csv", index=False); p = X.project.tolist()
print(f"{tier}: {len(X)} targets, r2 to the map of half A before {X.before.mean():.3f}; mean added A {X.nA.mean():.1f}, B {X.nB.mean():.1f}")
for c in ("add_A", "add_B", "add_random", "drop_wrong", "drop_wrong_add_B"): l, h = boot(X[c], p); print(f"  {c:17s} {X[c].mean():+.4f} [{l:+.4f},{h:+.4f}]")
v = X.add_B - X.add_random; l, h = boot(v, p); print(f"  B minus random    {v.mean():+.4f} [{l:+.4f},{h:+.4f}], positive in {(v > 0).sum()} of {len(v)}")
