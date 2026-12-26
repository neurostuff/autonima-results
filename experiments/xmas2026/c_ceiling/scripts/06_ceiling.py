"""Main result: ceiling C(k, a), observed r2 and normalized performance NP for all 27 targets.

usage: 06_ceiling.py <shard> <nshards>    writes work/ceiling_<shard>.csv; 07 merges.
"""
import csv, sys
import numpy as np
import scipy.sparse as sp
import core as c

shard, nsh = int(sys.argv[1]), int(sys.argv[2])
T = [r for r in csv.DictReader(open(c.BET / "tables/targets.csv"))]
alltargets = [(r["project"], r["target"]) for r in T]
N_SPLIT, G, N_JK, N_BOOT = 200, 20, 40, 60


def z(pap, idx):
    return c.fast_z(pap.m[pap.rows_of(np.asarray(idx, int))])


def split_r(pap, perms, keep=None):
    """Mean split-half r over fixed permutations; keep = boolean mask of papers (paired across jackknife)."""
    h = pap.n // 2; rs, n1, n2 = [], [], []
    for o in perms:
        a, b = o[:h], o[h:]
        if keep is not None:
            a, b = a[keep[a]], b[keep[b]]
        rs.append(c.corr(z(pap, a), z(pap, b))); n1.append(len(a)); n2.append(len(b))
    return float(np.mean(rs)), float(np.mean(n1)), float(np.mean(n2))


def theta(pap, perms, keep=None):
    return c.theta_from_r(*split_r(pap, perms, keep))


out = []
for i, r in enumerate(T):
    if i % nsh != shard: continue
    p, t = r["project"], r["target"]
    rng = np.random.default_rng(c.PY_SEED + i)
    Ed = c.expert_papers(p, t); E = c.Papers(c.gold(p)[0], Ed)
    Pd = c.run_papers(p, r["run"], r["column"]); P = c.Papers(c.pipeline(p, r["run"])[0], Pd)
    nE, nP = E.n, P.n
    Sx = [E.keys.index(s) for s in P.keys if s in Ed]; Sp = [j for j, s in enumerate(P.keys) if s in Ed]
    Ap = [j for j, s in enumerate(P.keys) if s not in Ed]; k, a = len(Sx), len(Ap)
    zE, zP = z(E, range(nE)), z(P, range(nP))
    obs = c.corr(zE, zP) ** 2
    perms = [rng.permutation(nE) for _ in range(N_SPLIT)]
    th = theta(E, perms)
    C = c.model_r(th, nE, nP, k) ** 2
    row = dict(project=p, target=t, n_expert=nE, n_pipeline=nP, shared=k, added=a, f=k / nE, theta=th, r2_obs=obs, C=C,
               C_k0=c.model_r(th, nE, nP, 0) ** 2, C_same_size_indep=c.model_r(th, nE, nE, 0) ** 2, NP=obs / C)
    # (2) fresh papers bootstrapped from E: upper bound
    b = []
    for _ in range(N_BOOT):
        s = rng.choice(nE, k, replace=False); b.append(c.corr(zE, z(E, np.r_[s, rng.integers(nE, size=a)])) ** 2)
    row["C_bootstrap_upper"] = np.mean(b)
    # (3) foreign fresh papers: lower bound
    others = [(q, u) for q, u in alltargets if q != p]; b = []
    for _ in range(20):
        s = rng.choice(nE, k, replace=False); m = [E.m[E.rows_of(s)]]
        q, u = others[int(rng.integers(len(others)))]
        F = c.Papers(c.gold(q)[0], c.expert_papers(q, u)); m.append(F.m[F.rows_of(rng.integers(F.n, size=a))])
        b.append(c.corr(zE, c.fast_z(sp.vstack(m).tocsr())) ** 2)
    row["C_foreign_lower"] = np.mean(b)
    # wrong target, scored with its own ceiling (k = 0)
    w = []
    for q, u in others:
        F = c.expert_papers(q, u); Fp = c.Papers(c.gold(q)[0], F)
        x = c.corr(zE, c.fast_z(Fp.m)) ** 2; w.append((x, x / c.model_r(th, nE, Fp.n, 0) ** 2))
    w = np.array(w); row.update(r2_wrong_target=w[:, 0].mean(), NP_wrong_target=w[:, 1].mean(), NP_wrong_target_max=w[:, 1].max())
    # pipeline's own per-paper information, and the ceiling that uses it
    pp = [rng.permutation(nP) for _ in range(N_SPLIT)]
    thP = theta(P, pp); row.update(theta_pipeline=thP)
    row["C_pipeline_noise"] = ((1 + k / (nE * nP * (th * thP) ** .5)) / np.sqrt((1 + 1 / (nE * th)) * (1 + 1 / (nP * thP)))) ** 2
    row["NP_pipeline_noise"] = obs / row["C_pipeline_noise"]
    # decomposition
    zES, zPS = z(E, Sx), z(P, Sp)
    row.update(r2_shared_coding=c.corr(zES, zPS) ** 2, r2_expertS_vs_E=c.corr(zES, zE) ** 2, r2_expertS_expected=c.model_r(th, nE, k, k) ** 2,
               r2_pipeS_vs_E=c.corr(zPS, zE) ** 2)
    zH = c.fast_z(sp.vstack([E.m[E.rows_of(np.array(Sx))], P.m[P.rows_of(np.array(Ap))]]).tocsr())
    row["r2_expertS_plus_added"] = c.corr(zH, zE) ** 2; row["NP_expertS_plus_added"] = row["r2_expertS_plus_added"] / C
    if a >= 10:
        A = P.m[P.rows_of(np.array(Ap))]; rA = c.corr(c.fast_z(A), zE)
        Apap = c.Papers(c.pipeline(p, r["run"])[0], {P.keys[j]: Pd[P.keys[j]] for j in Ap}); thA = theta(Apap, [rng.permutation(a) for _ in range(100)])
        relE, relA = nE * th / (1 + nE * th), a * thA / (1 + a * thA)
        row.update(r2_added_only=rA ** 2, C_added_only=c.model_r(th, nE, a, 0) ** 2, NP_added_only=rA ** 2 / c.model_r(th, nE, a, 0) ** 2,
                   theta_added=thA, true_r_added=rA / np.sqrt(relE * relA))
    # held-out expert papers (never used by the pipeline): how close is each map to what expert-grade papers converge to?
    # r with a held-out expert map / sqrt(its reliability) estimates r with the infinite-literature expert map.
    Hx = [j for j in range(nE) if j not in set(Sx)]; h = len(Hx)
    rel = lambda n: n * th / (1 + n * th)
    zH_ = z(E, Hx)
    row.update(n_heldout=h, r_pipe_heldout=c.corr(zP, zH_), r_expertS_heldout=c.corr(zES, zH_), pipe_to_truth=c.corr(zP, zH_) / rel(h) ** .5,
               expert_to_truth=rel(nE) ** .5, expert_team_same_n_to_truth=rel(nP) ** .5)
    # delete-a-group jackknife over the union of papers
    U = list(dict.fromkeys(E.keys + P.keys)); g = dict(zip(U, rng.permutation(len(U)) % G))
    gE, gP = np.array([g[s] for s in E.keys]), np.array([g[s] for s in P.keys]); jk = []
    J = perms[:N_JK]
    for h in range(G):
        kE, kP = gE != h, gP != h
        zP_ = z(P, np.where(kP)[0])
        t_ = theta(E, J, kE); o_ = c.corr(z(E, np.where(kE)[0]), zP_) ** 2
        Hk = np.array([x for x in Hx if kE[x]]); rh = len(Hk) * t_ / (1 + len(Hk) * t_)
        tr = c.corr(zP_, z(E, Hk)) / rh ** .5; ex = (kE.sum() * t_ / (1 + kE.sum() * t_)) ** .5
        k_ = int(sum(kE[x] for x in Sx)); C_ = c.model_r(t_, kE.sum(), kP.sum(), k_) ** 2
        jk.append((o_ / C_, C_, t_, o_, max(tr, 1e-3), max(tr, 1e-3) / ex))
    jk = np.log(np.array(jk)); se = np.sqrt((G - 1) / G * ((jk - jk.mean(0)) ** 2).sum(0))
    row.update(se_logNP=se[0], se_logC=se[1], se_logtheta=se[2], se_logobs=se[3], se_logtruth=se[4], se_logtruthratio=se[5])
    out.append({x: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for x, v in row.items()})
    print(p[:12], t[:20].ljust(20), "nE %d nP %d k %d | truth P %.2f E %.2f (se %.2f) | obs %.3f C %.3f [k0 %.3f boot %.3f foreign %.3f] NP %.2f se %.2f | Ppn %.2f | wrong %.2f | added NP %.2f true_r %.2f | sharedcoding %.2f hybridNP %.2f" % (
        nE, nP, k, row["pipe_to_truth"], row["expert_to_truth"], se[4], obs, C, row["C_k0"], row["C_bootstrap_upper"], row["C_foreign_lower"], obs / C, se[0], row["NP_pipeline_noise"], row["NP_wrong_target"],
        row.get("NP_added_only", np.nan), row.get("true_r_added", np.nan), row["r2_shared_coding"], row["NP_expertS_plus_added"]), flush=True)
import pandas as pd
pd.DataFrame(out).to_csv(c.BET / f"work/ceiling_{shard}.csv", index=False)
