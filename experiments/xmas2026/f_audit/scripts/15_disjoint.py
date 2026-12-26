"""Does auditing help when no paper is on both sides? Reference = expert map of half A; papers of A removed from the pipeline map.
Partial r2 = the same after regressing out a generic activation map (all analyses the other reviews' runs selected).
python 15_disjoint.py <tier> -> tables/disjoint_<tier>.csv"""
import pickle, sys
import numpy as np, pandas as pd, auditlib as al
from common_load import load_run
src = open(al.HERE / "06_summary.py").read(); ns = dict(np=np, rng=np.random.default_rng(0), B=10000); exec(src[src.index("def boot("):src.index("def load(")], ns); boot = ns["boot"]
tier = sys.argv[1]; rng = np.random.default_rng(6); T = pickle.load(open(al.BET / f"work/scored_{tier}.pkl", "rb")); runs, out = {}, []; U = lambda L: set().union(*L) if len(L) else set()
import fastmkda as fm, scipy.sparse as sp
gen = {}                                                                # per review: density of everything its run selected
for p in dict.fromkeys(t["p"] for t in T):
    r = next(t["r"] for t in T if t["p"] == p); b_ = load_run(p, r)["bank"]; rows = sorted(U([t["rows"] for t in T if t["p"] == p])); gen[p] = np.bincount(np.concatenate([b_.vox(k) for k in rows]), minlength=b_.nvox) / len(rows)
def resid(z, G): return z - np.polyval(np.polyfit(G, z, 1), G)
for t in T:
    if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
    run = runs[t["p"]]; b, d, S = run["bank"], run["dec"], t["S"].reset_index(drop=True); name = {k: i for i, k in b.index.items()}
    gids = [a for a, m in d["member"].items() if t["g"] in m and f"g:{a}" in b.index]; owner = {}
    for pm, L in d["gold"].items():
        for a in L: owner.setdefault(a, set()).add(pm)                 # dementia entries pool several papers
    entries = sorted({tuple(sorted(owner[a])) for a in gids})
    if len(entries) < 6: continue
    papers_of = lambda k: owner[name[k][2:]] if name[k][0] == "g" else {name[k][2:].split("_analysis")[0]}
    D_, A_ = [c - tr for c, tr in zip(S.cur, S.truth)], [tr - c for c, tr in zip(S.cur, S.truth)]
    def after(ix): return (t["rows"] - U([D_[i] for i in ix])) | U([A_[i] for i in ix])
    foci = S.foci.fillna(0).to_numpy(); M = dict(before=t["rows"], full=after(range(len(S))), drop_only=t["rows"] - U(D_), infl_x_p_20=after(np.argsort(-(S.infl * S.p_lenient).to_numpy())[:20]), foci_20=after(np.argsort(-foci, kind="stable")[:20]), random_20=after(rng.permutation(len(S))[:20]), add_only=t["rows"] | U(A_), full_strict=(t["rows"] - U([x for x, s in zip(D_, S.seen) if s])) | U([x for x, s in zip(A_, S.seen) if s]))
    after_seen = lambda ix: (t["rows"] - U([D_[i] for i in ix if S.seen[i]])) | U([A_[i] for i in ix if S.seen[i]])      # strict truth: only decisions the experts demonstrably made
    M["infl_x_p_20_strict"] = after_seen(np.argsort(-(S.infl * S.p_strict).to_numpy())[:20]); M["foci_20_strict"] = after_seen(np.argsort(-foci, kind="stable")[:20])
    G = np.mean([v for q, v in gen.items() if q != t["p"]], 0); uns = np.array(sorted(set(t["A"].k[~t["A"].sel]) - U(A_)))
    for rep in range(10):
        o = rng.permutation(len(entries)); inA = U([set(entries[i]) for i in o[:len(o) // 2]]); ref = al.State(b, [b.index[f"g:{a}"] for a in gids if owner[a] & inA]).zmap(); refr = resid(ref, G); par = {}
        def g(R, lab=None):
            if not R: par[lab] = 0.0; return 0.0
            z = al.State(b, R).zmap(); par[lab] = fm.r2(resid(z, G), refr); return fm.r2(z, ref)
        cut = {k: {x for x in v if not (papers_of(x) & inA)} for k, v in M.items()}; row = dict(project=t["p"], column=t["c"], rep=rep, n_before=len(cut["before"]), n_full=len(cut["full"]), expert_other_half=g({b.index[f"g:{a}"] for a in gids if not (owner[a] & inA)}, "expert_other_half"), generic_map=fm.r2(G, ref), **{k: g(v, k) for k, v in cut.items()})
        n = min(len(cut["full"]), len(cut["before"])); row["before_thinned_to_full_n"] = g(set(rng.choice(sorted(cut["before"]), n, replace=False).tolist()), "before_thinned_to_full_n") if n else 0.0
        u = [k for k in uns if not (papers_of(k) & inA)]; row["off_target"] = g(set(rng.choice(u, min(len(u), len(cut["before"])), replace=False).tolist()), "off_target"); row.update({f"partial_{k}": v for k, v in par.items()}); out.append(row)
X = pd.DataFrame(out).groupby(["project", "column"], as_index=False).mean(numeric_only=True); X.to_csv(al.BET / f"tables/disjoint_{tier}.csv", index=False); p = X.project.tolist()
print(f"{tier}: {len(X)} targets; analyses in map before {X.n_before.mean():.0f}, after full audit {X.n_full.mean():.0f}")
cols = ("before", "before_thinned_to_full_n", "off_target", "full", "expert_other_half")
l, h = boot(X.generic_map, p); print(f"  generic map alone: r2 {X.generic_map.mean():.3f} [{l:.3f},{h:.3f}]")
for pre in ("", "partial_"):
    print("  " + ("r2" if not pre else "partial r2, generic map removed") + ": " + ", ".join(f"{c} {X[pre + c].mean():.3f}" for c in cols))
    for a, c in (("full", "before"), ("full_strict", "before"), ("drop_only", "before"), ("add_only", "before"), ("infl_x_p_20", "before"), ("foci_20", "before"), ("random_20", "before"), ("infl_x_p_20_strict", "before"), ("foci_20_strict", "before"), ("infl_x_p_20", "foci_20"), ("full", "before_thinned_to_full_n"), ("before", "off_target"), ("expert_other_half", "before")):
        v = X[pre + a] - X[pre + c]; l, h = boot(v, p); print(f"    {a:18s} minus {c:25s} {v.mean():+.4f} [{l:+.4f},{h:+.4f}], positive in {(v > 0).sum()} of {len(v)}")
