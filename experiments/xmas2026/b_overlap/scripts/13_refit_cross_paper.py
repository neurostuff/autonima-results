"""Layer 2 refit: papers whose participants overlap merged into one experiment. Tested against merging the same number and sizes of
randomly chosen papers. Base = one experiment per paper (so layer 1 cannot leak in); also run on the maps as published."""
import sys, warnings
import networkx as nx, numpy as np, pandas as pd
from scipy.stats import binomtest
from ovlib import *
warnings.filterwarnings("ignore"); 
def quick_draw(b0, z0, c, props):
    """r2 with the base map, number of significant voxels, and base-significant voxels lost, all from the joint table of the two count maps."""
    V = len(c); tail = np.clip(np.cumsum(f.poisson_binomial(props)[::-1])[::-1], np.finfo(float).tiny, 1.0); n1, n0 = len(tail), len(z0[0]); J = np.bincount(b0 * n1 + c, minlength=n0 * n1).reshape(n0, n1); h = J.sum(0); ge = np.cumsum(h[::-1])[::-1]
    q = np.minimum.accumulate(np.where(ge > 0, tail * V / np.maximum(ge, 1), np.inf)); s1 = q <= .05; z1 = np.clip(f.norm.isf(tail), 0, None); g = J.sum(1); a0, s0 = z0; mx, my = g @ a0 / V, h @ z1 / V
    return ((a0 @ J @ z1 / V - mx * my) ** 2) / ((g @ a0 ** 2 / V - mx ** 2) * (h @ z1 ** 2 / V - my ** 2)), int(h[s1].sum()), int(J[s0][:, ~s1].sum())
D0 = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; rng = np.random.default_rng(2)  # draws for the confirmed bound; a quarter of that for the two looser ones
def quick(count, props):
    """Same numbers as fastmkda.fit_rows, from the count map and coverage shares only: returns raw z per voxel and an FDR-significant mask."""
    tail = np.clip(np.cumsum(f.poisson_binomial(props)[::-1])[::-1], np.finfo(float).tiny, 1.0); ge = np.cumsum(np.bincount(count, minlength=len(tail))[::-1])[::-1]
    q = np.minimum.accumulate(np.where(ge > 0, tail * len(count) / np.maximum(ge, 1), np.inf)); return np.clip(f.norm.isf(tail), 0, None)[count], (q <= .05)[count]
W = pd.read_csv(ROOT / "tables/within_paper_groups.csv", dtype=str); S = pd.read_csv(ROOT / "work/pairs/study_pairs.csv", dtype={"study_a": str, "study_b": str}); AP = pd.read_csv(ROOT / "work/pairs/adjudicated_pairs.csv", dtype=str); DIFF = AP[(AP.verdict == "different") & (AP.role == "tier1") & (AP.n_shared.astype(float) >= 2)]  # same lab, judged different people
S = S[S.level.notna()]; out = []
for pr in sorted(set(T.project)):
    L = lib(pr); an = annot(pr); w = W[W.project == pr]; paper = dict(zip(w.analysis_id, w.paper_group)); study = dict(zip(w.analysis_id, w.study_id))
    for tg in T[T.project == pr].target:
        ids = L.valid(f.load_annotation_ids(an, tg)); st = set(study[i] for i in ids); m1 = L.experiments(ids, paper); names = list(dict.fromkeys(paper[i] for i in ids)); dn = m1.toarray().astype(np.uint8); base = f.fit_rows(m1); raw = L.fit(ids)
        for lv, nm in ((3, "confirmed"), (2, "conf_prob"), (1, "with_weak")):
            D = D0 if lv == 3 else D0 // 4; G = nx.Graph(); G.add_nodes_from(names); e = [(r.study_a, r.study_b) for r in S[(S.project == pr) & (S["level"] >= lv)].itertuples() if r.study_a in st and r.study_b in st]
            first = {}; [first.setdefault(study[i], paper[i]) for i in ids]; G.add_edges_from((first[a], first[b]) for a, b in e); comps = [sorted(c) for c in nx.connected_components(G) if len(c) > 1]
            if not comps: continue
            key = {x: "|".join(c) for c in comps for x in c}; m = L.fit(ids, {i: key.get(paper[i], paper[i]) for i in ids})
            row = dict(project=pr, target=tg, bound=nm, papers=len(names), merged_groups=len(comps), papers_in_groups=sum(map(len, comps)), samples=m.n) | compare(base, m)
            row["r2_vs_published"] = f.r2(raw.z, m.z); row["r2_papers_vs_published"] = f.r2(raw.z, base.z); sizes = [len(c) for c in comps]; nr, ns, nl = [], [], []; csc = m1.tocsr(); prop = np.asarray(m1.mean(1)).ravel(); bs = base.z_fdr > f.Z_THR; chk = quick(m.count, np.asarray(L.experiments(ids, {i: key.get(paper[i], paper[i]) for i in ids}).mean(1)).ravel()); t0 = np.clip(np.cumsum(f.poisson_binomial(prop)[::-1])[::-1], np.finfo(float).tiny, 1.0); lev = np.arange(len(t0)); sg = np.zeros(len(t0), bool); sg[np.unique(base.count[bs])] = True; z0 = (np.clip(f.norm.isf(t0), 0, None), sg)
            qd = quick_draw(base.count, z0, m.count, np.asarray(L.experiments(ids, {i: key.get(paper[i], paper[i]) for i in ids}).mean(1)).ravel()); assert abs(qd[0] - row["r2"]) < 1e-6 and abs(qd[1] - row["sig_after"]) < 20 and abs(qd[2] - row["lost"]) < 20, (qd, row)
            assert np.abs(chk[0] - m.z).max() < 1e-6 and (chk[1] == (m.z_fdr > f.Z_THR)).mean() > .9999
            for _ in range(D):
                pick = rng.permutation(len(names))[:sum(sizes)]; c = base.count.copy(); pp = [np.delete(prop, pick)]; k = 0
                for z in sizes: h = dn[pick[k:k + z]].sum(0, dtype=np.int64); c -= h - (h > 0); pp.append([(h > 0).mean()]); k += z
                a, b, e_ = quick_draw(base.count, z0, c, np.concatenate(pp)); nr.append(a); ns.append(b); nl.append(e_)
            row |= dict(null_r2_p5=np.quantile(nr, .05), null_r2_median=np.median(nr), p_r2=(1 + sum(x <= row["r2"] for x in nr)) / (D + 1), null_sig_median=np.median(ns), p_sig_fewer=(1 + sum(x <= row["sig_after"] for x in ns)) / (D + 1), null_lost_median=np.median(nl), draws=D)
            pool = [(names.index(first[a]), names.index(first[b])) for a, b in DIFF[DIFF.project == pr][["entry_a", "entry_b"]].values if a in first and b in first and first[a] != first[b]]; need = sum(sizes) - len(sizes); lr = []; row["same_lab_pool"] = len(pool)
            if len({x for z in pool for x in z}) >= 2 * need + 2 and len(pool) >= 5:
                for _ in range(D):
                    used, ch = set(), []
                    for j in rng.permutation(len(pool)):
                        if not used & set(pool[j]): ch.append(pool[j]); used |= set(pool[j])
                        if len(ch) == need: break
                    if len(ch) < need: continue
                    c = base.count.copy(); pp = [np.delete(prop, sorted(used))]
                    for z in ch: h = dn[list(z)].sum(0, dtype=np.int64); c -= h - (h > 0); pp.append([(h > 0).mean()])
                    lr.append(quick_draw(base.count, z0, c, np.concatenate(pp))[0])
            if len(lr) >= 50: row |= dict(samelab_r2_median=np.median(lr), samelab_r2_p5=np.quantile(lr, .05), p_r2_samelab=(1 + sum(x <= row["r2"] for x in lr)) / (len(lr) + 1))
            out.append(row); print("SL %.4f p=%.3f" % (row.get("samelab_r2_median", np.nan), row.get("p_r2_samelab", np.nan)), pr[:9], tg[:20], nm, sizes, "r2 %.4f null med %.4f p5 %.4f p=%.3f | dice %.3f sig %d->%d (null %d, p=%.3f) clus %d->%d lost %d gained %d" % (row["r2"], row["null_r2_median"], row["null_r2_p5"], row["p_r2"], row["dice"], row["sig_before"], row["sig_after"], row["null_sig_median"], row["p_sig_fewer"], row["clusters_before"], row["clusters_after"], row["clusters_lost"], row["clusters_gained"]), flush=True)
            pd.DataFrame(out).to_csv(ROOT / "tables/refit_cross_paper.csv", index=False)
o = pd.DataFrame(out)
for b, g in o.groupby("bound"):
    n = int((g.p_r2 <= .05).sum()); print(b, "targets with a merge", len(g), "r2 below null 5th pct", n, "binomial p", round(binomtest(n, len(g), .05, alternative="greater").pvalue, 4), "median r2", round(g.r2.median(), 4), "min", round(g.r2.min(), 4), "median dice", round(g.dice.median(), 3), "| same-lab null: targets", int(g.p_r2_samelab.notna().sum()), "below", int((g.p_r2_samelab <= .05).sum()))
