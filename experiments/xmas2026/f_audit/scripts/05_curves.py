"""Simulate audits. python 05_curves.py <tier> <level: study|analysis> <scenario> -> work/curves_*.pkl (resumable per target)"""
import pickle, sys, time, importlib
import numpy as np, pandas as pd
import auditlib as al
from common_load import load_run, load_target
corrected = importlib.import_module("03_items").corrected
K = 100; NR, NT = 100, 30
tier, level, sc = sys.argv[1:4]; rng = np.random.default_rng(7)
T = pickle.load(open(al.BET / f"work/scored_{tier}.pkl", "rb")); f = al.BET / f"work/curves_{tier}_{level}_{sc}.pkl"
done = pickle.load(open(f, "rb")) if f.exists() else {}
budget, t0 = float(sys.argv[4]) if len(sys.argv) > 4 else 540, time.time()
runs = {}


def setup(t):
    if level == "study":
        D = t["S"].copy(); tr = corrected(D, sc)
        D["add"] = [frozenset(b - a) for a, b in zip(D.cur, tr)]; D["drop"] = [frozenset(a - b) for a, b in zip(D.cur, tr)]
        D["contrib"] = (D.state == "in").astype(int)
        D["flip"] = [((), tuple(c)) if len(c) else None for c in D.cur]
    else:
        D = t["A"].copy(); D["contrib"] = D.sel.astype(int); e = D[f"err_{sc}"]
        D["add"] = [frozenset([k]) if (x and not s) else frozenset() for k, x, s in zip(D.k, e, D.sel)]
        D["drop"] = [frozenset([k]) if (x and s) else frozenset() for k, x, s in zip(D.k, e, D.sel)]
        D["flip"] = [((), (k,)) if s else ((k,), ()) for k, s in zip(D.k, D.sel)]
    D["err"] = [bool(a or b) for a, b in zip(D["add"], D["drop"])]; D["p"] = D[f"p_{sc}"]; D["foci"] = D.foci.fillna(0)
    return D.reset_index(drop=True)


def walk(st0, D, order, ks):
    st = st0.copy(); out, last = {}, 0; g = st.r2_ref()
    for i, j in enumerate(order[:max(ks)], 1):
        if D.err[j]: st.apply(D["add"][j], D["drop"][j], refresh=False); last = -1
        if i in ks:
            if last == -1: st._refresh(); g = st.r2_ref(); last = 0
            out[i] = g
    for k in ks: out.setdefault(k, g if last == 0 else None)
    if any(v is None for v in out.values()):
        st._refresh(); g = st.r2_ref(); out = {k: g if v is None else v for k, v in out.items()}
    return out


def greedy(st0, D, ks):
    """Re-rank by influence x P after each check (each of the first 20, then every 10th)."""
    st = st0.copy(); s0 = (D.infl * D.p).to_numpy().copy(); cand = list(np.argsort(-s0)[:200]); out = {}; s = dict((j, s0[j]) for j in cand); n = 0
    for i in range(1, min(K, len(D)) + 1):
        if cand and i > 1 and (i <= 20 or i % 10 == 0):
            for j in cand:
                fl = D.flip[j]
                if fl: s[j] = (1 - st.what_if(*fl)[0]) * D.p[j]
        if not cand: break
        j = max(cand, key=s.get); cand.remove(j)
        if D.err[j]: st.apply(D["add"][j], D["drop"][j])
        out[i] = st.r2_ref()
    return {k: out.get(k, st.r2_ref()) for k in ks}


def oracle(st0, D, ks):
    st = st0.copy(); left = list(np.flatnonzero(D.err)); out = {}; now = st.r2_ref(); gain = {}
    for i in range(1, K + 1):
        if left:
            if i % 10 == 1: gain = {j: st.what_if(D["add"][j], D["drop"][j], True)[1] - now for j in left}
            while True:                                         # lazy greedy
                j = max(left, key=gain.get); g = st.what_if(D["add"][j], D["drop"][j], True)[1] - now
                if g >= gain[j] - 1e-12 or g >= sorted((gain[x] for x in left), reverse=True)[min(1, len(left) - 1)]: gain[j] = g; break
                gain[j] = g
            if gain[j] > 0: st.apply(D["add"][j], D["drop"][j]); left.remove(j); now = st.r2_ref()
        out[i] = now
    return {k: out[k] for k in ks}


for t in T:
    key = (t["p"], t["c"])
    if key in done: continue
    if time.time() - t0 > budget: print("budget reached, rerun to continue"); break
    if t["p"] not in runs: runs = {t["p"]: load_run(t["p"], t["r"])}
    run = runs[t["p"]]; st0 = al.State(run["bank"], t["rows"], t["ref"]); D = setup(t); n = len(D); ks = [k for k in KS] if (KS := al.KS) else 0
    allk = list(range(1, K + 1)); full = walk(st0, D, list(range(n)), [n])[n]; R = dict(before=st0.r2_ref(), full=full, n=n, n_err=int(D.err.sum()), n_in=int(D.contrib.sum()))
    order = lambda s: np.argsort(-np.asarray(s, float), kind="stable"); C = {}
    mean = lambda runs_: {k: float(np.mean([r[k] for r in runs_])) for k in ks}; J = lambda: rng.random(n)
    C["random"] = mean([walk(st0, D, rng.permutation(n), ks) for _ in range(NR)])
    C["random_in"] = mean([walk(st0, D, order(D.contrib + J()), ks) for _ in range(NR)])
    cf = D.conf.fillna(D.conf.median()).to_numpy(float)
    C["lowconf"] = mean([walk(st0, D, order(-cf + 1e-6 * J()), ks) for _ in range(NT)])
    C["lowconf_in"] = mean([walk(st0, D, order(10 * D.contrib - cf + 1e-6 * J()), ks) for _ in range(NT)])
    for nm, s in dict(foci=D.foci, foci_x_p=D.foci * D.p, perr=D.p, infl=D.infl, infl_x_p=D.infl * D.p, infl_known_err=D.infl * D.err).items():
        C[nm] = walk(st0, D, order(s), allk)
    C["greedy"] = greedy(st0, D, ks); C["oracle"] = oracle(st0, D, ks)
    R["curves"] = C; o = order(D.infl * D.p)[:20]; R["hits20"] = {nm: int(D.err[order(s)[:20]].sum()) for nm, s in dict(foci=D.foci, perr=D.p, infl=D.infl, infl_x_p=D.infl * D.p).items()}
    R["hits20"]["random"] = 20 * D.err.mean(); done[key] = R; pickle.dump(done, open(f, "wb"))
    print(f"{time.time()-t0:5.0f}s {key[1]:32s} n={n} err={R['n_err']} {R['before']:.3f}->{full:.3f} | k20 " + " ".join(f"{a}={C[a][20]:.3f}" for a in C), flush=True)
