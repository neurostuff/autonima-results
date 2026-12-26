"""Does the ceiling estimator work? Everything here uses expert papers only, so the right answer is known.

A. design check   : for each target, split E into truth T, k shared papers (in T) and fresh papers, at the
                    pipeline's real k/n and a/n proportions, scaled down by alpha so no paper is used twice.
                    Direct r2 against the model's r2 (theta from T's own split-half).
B. masquerade     : pretend a random n0-paper subset of a large target is the whole expert set; estimate its
                    ceiling from it alone; score a real, disjoint n2-paper "second team" (k shared).
C. contamination  : as A, but a share c of the fresh papers comes from other projects' expert sets.
"""
import csv, sys
import numpy as np
import core as c

rng = np.random.default_rng(c.PY_SEED)
T = {(r["project"], r["target"]): r for r in csv.DictReader(open(c.BET / "tables/targets.csv"))}


def theta_hat(pap, idx, rng, n_split=20):
    idx = np.asarray(idx); h = len(idx) // 2; rs = []
    for _ in range(n_split):
        o = rng.permutation(idx)
        rs.append(c.corr(c.fast_z(pap.m[pap.rows_of(o[:h])]), c.fast_z(pap.m[pap.rows_of(o[h:])])))
    return c.theta_from_r(np.mean(rs), h, len(idx) - h)


def z(pap, idx):
    return c.fast_z(pap.m[pap.rows_of(np.asarray(idx, int))])


import scipy.sparse as sp
allp = {}
for p in sorted({p for p, _ in T}):
    lib = c.gold(p)[0]
    papers = {}
    for (q, t) in T:
        if q == p:
            for s, a in c.expert_papers(q, t).items():
                papers.setdefault(s, []); papers[s] = sorted(set(papers[s]) | set(a))
    allp[p] = c.Papers(lib, papers)

rows, D = [], 40
for (p, t), info in T.items():
    pap = c.Papers(c.gold(p)[0], c.expert_papers(p, t)); n = pap.n
    k, a = int(info["shared"]), int(info["added"])
    alpha = n / (n + a)
    n1, k1, a1 = max(2, round(alpha * n)), round(alpha * k), max(0, round(alpha * a))
    while n1 + a1 > n: a1 -= 1
    for cont in (0.0, 0.25, 0.5, 1.0):
        res = []
        for _ in range(D):
            o = rng.permutation(n); tr, fresh = o[:n1], o[n1:n1 + a1]
            nc = round(cont * len(fresh))
            m = [pap.m[pap.rows_of(np.r_[tr[:k1], fresh[:len(fresh) - nc]].astype(int))]]
            if nc:
                others = [q for q in allp if q != p]
                for q in rng.choice(others, nc):
                    j = int(rng.integers(allp[q].n)); m.append(allp[q].m[allp[q].rows_of([j])])
            obs = c.corr(z(pap, tr), c.fast_z(sp.vstack(m).tocsr())) ** 2
            if cont == 0:
                th = theta_hat(pap, tr, rng); pred = c.model_r(th, n1, k1 + a1, k1) ** 2
            res.append((obs, pred if cont == 0 else np.nan))
        res = np.array(res)
        if cont == 0:
            base = res[:, 1].mean()
        rows.append(dict(project=p, target=t, n=n, k=k, a=a, alpha=round(alpha, 3), n1=n1, k1=k1, a1=a1, contamination=cont,
                         r2_direct=round(res[:, 0].mean(), 4), r2_sd=round(res[:, 0].std(), 4), r2_model=round(base, 4), np_ratio_of_means=round(res[:, 0].mean() / base, 4)))
    x = rows[-4:]; print(p[:14], t[:20].ljust(20), n1, k1, a1, "direct %.3f model %.3f" % (x[0]["r2_direct"], x[0]["r2_model"]), "NP by contamination", [r["np_ratio_of_means"] for r in x], flush=True)
with open(c.BET / "tables/check_design.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

# B. masquerade: large targets cut down
rows = []
for (p, t), info in T.items():
    pap = c.Papers(c.gold(p)[0], c.expert_papers(p, t)); n = pap.n
    for n0 in (20, 40, 60, 80):
        for f_ in (0.0, 0.5):
            for ratio in (1.0, 2.0):
                k = round(f_ * n0); a = round(ratio * n0) - k
                if n0 + a > n: continue
                res = []
                for _ in range(30):
                    o = rng.permutation(n); E0, fr = o[:n0], o[n0:n0 + a]
                    th = theta_hat(pap, E0, rng, 15)
                    res.append((c.corr(z(pap, E0), z(pap, np.r_[E0[:k], fr])) ** 2, c.model_r(th, n0, k + a, k) ** 2, np.log(th)))
                r = np.array(res)
                rows.append(dict(project=p, target=t, n=n, n0=n0, f=f_, n2=k + a, r2_true=r[:, 0].mean().round(4), r2_true_sd=r[:, 0].std().round(4), r2_pred=r[:, 1].mean().round(4),
                                 r2_pred_sd=r[:, 1].std().round(4), log_theta_sd=r[:, 2].std().round(4)))
with open(c.BET / "tables/check_masquerade.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
import pandas as pd
d = pd.DataFrame(rows); d["err"] = d.r2_pred - d.r2_true
print(d.groupby(["n0", "f"]).agg(cells=("err", "size"), true=("r2_true", "mean"), pred=("r2_pred", "mean"), bias=("err", "mean"), mae=("err", lambda x: x.abs().mean())).round(3))
print("overall MAE %.4f bias %.4f" % (d.err.abs().mean(), d.err.mean()))
