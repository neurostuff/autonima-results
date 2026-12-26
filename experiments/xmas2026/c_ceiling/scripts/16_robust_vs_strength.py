"""Are the robust expert voxels simply the strong ones, and do they replicate among experts? For each target: median expert z of robust and fragile expert
voxels, and how often each kind is significant when the expert's papers are split in random halves (both halves are half-size, so rates are low in general)."""
import numpy as np, pandas as pd
import core as c, fastmkda as fm
rows = []
for p, t in c.targets():
    q = np.load(c.BET / f"work/multiverse_{p}__{t}.npz"); sh, ex = q["share"], q["expert"]
    if ex.sum() == 0: continue
    E = c.Papers(c.gold(p)[0], c.expert_papers(p, t)); z = c.fast_z(E.m); rng = np.random.default_rng(c.PY_SEED); hit = np.zeros(len(sh)); D = 10
    for _ in range(D):
        o = rng.permutation(E.n); h = E.n // 2
        for a in (o[:h], o[h:]): hit += (E.z(a, full=True).z_fdr > 1.96) / (2 * D)
    R, F = ex & (sh >= .9), ex & (sh < .5); m = lambda v, k: float(np.median(v[k])) if k.any() else np.nan; mm = lambda v, k: float(v[k].mean()) if k.any() else np.nan
    rows.append(dict(project=p, target=t, n_robust=int(R.sum()), n_fragile=int(F.sum()), z_robust=m(z, R), z_fragile=m(z, F), half_robust=mm(hit, R), half_fragile=mm(hit, F)))
D = pd.DataFrame(rows).round(3); D.to_csv(c.BET / "tables/robust_vs_strength.csv", index=False); print(D.to_string()); print(D.mean(numeric_only=True).round(3))
