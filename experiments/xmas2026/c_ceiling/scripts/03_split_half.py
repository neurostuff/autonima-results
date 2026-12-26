"""Agreement between two DISJOINT sets of m expert papers, for m up to n/2, per target.

Output: tables/split_half_curve.csv (r, r2, dice per target and m, over random disjoint pairs) and the
implied theta (signal variance / single-paper noise variance) at each m. A flat theta(m) means the
one-parameter model holds and can be extrapolated."""
import csv
import numpy as np
import core as c, fastmkda as fm

NP = 60
grid = [5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120]
rows = []
for p, t in c.targets(include_dementia=True):
    rng = np.random.default_rng(c.PY_SEED)
    pap = c.Papers(c.gold(p)[0], c.expert_papers(p, t))
    n, half = pap.n, pap.n // 2
    for m in sorted({g for g in grid if g < half} | {half}):
        r = []
        for _ in range(NP):
            o = rng.permutation(n)
            r.append(c.corr(c.fast_z(pap.m[pap.rows_of(o[:m])]), c.fast_z(pap.m[pap.rows_of(o[m:2 * m])])))
        r = np.array(r)
        rows.append(dict(project=p, target=t, n=n, m=m, is_half=m == half, r=r.mean().round(4), r_sd=r.std().round(4), r2=(r**2).mean().round(4),
                         theta=round(c.theta_from_r(r.mean(), m, m), 5)))
    print(p[:15], t[:22], n, " ".join(f"{x['m']}:{x['r2']:.2f}/{x['theta']:.3f}" for x in rows if x["target"] == t and x["project"] == p), flush=True)
with open(c.BET / "tables/split_half_curve.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
