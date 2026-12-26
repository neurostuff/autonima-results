"""Is the real merge special, or do overlapping papers simply report more foci? Same test as 13, but every random paper is drawn from the ten
papers whose brain coverage is closest to the real one it stands in for. Bounds: confirmed, confirmed + probable. Added after seeing 13 (exploratory)."""
import sys, warnings
import networkx as nx, numpy as np, pandas as pd
from ovlib import *
warnings.filterwarnings("ignore"); D = int(sys.argv[1]) if len(sys.argv) > 1 else 300; rng = np.random.default_rng(5)
W = pd.read_csv(ROOT / "tables/within_paper_groups.csv", dtype=str); S = pd.read_csv(ROOT / "work/pairs/study_pairs.csv", dtype={"study_a": str, "study_b": str}); S = S[S.level.notna()]; out = []
def r2_of(b0, z0, c, props):
    t = np.clip(np.cumsum(f.poisson_binomial(props)[::-1])[::-1], np.finfo(float).tiny, 1.0); z1 = np.clip(f.norm.isf(t), 0, None); J = np.bincount(b0 * len(t) + c, minlength=len(z0) * len(t)).reshape(len(z0), len(t)); V = len(c); g, h = J.sum(1), J.sum(0); mx, my = g @ z0 / V, h @ z1 / V
    return ((z0 @ J @ z1 / V - mx * my) ** 2) / ((g @ z0 ** 2 / V - mx ** 2) * (h @ z1 ** 2 / V - my ** 2))
for pr in sorted(set(T.project)):
    L = lib(pr); an = annot(pr); w = W[W.project == pr]; paper = dict(zip(w.analysis_id, w.paper_group)); study = dict(zip(w.analysis_id, w.study_id))
    for tg in T[T.project == pr].target:
        ids = L.valid(f.load_annotation_ids(an, tg)); st = set(study[i] for i in ids); m1 = L.experiments(ids, paper); names = list(dict.fromkeys(paper[i] for i in ids)); dn = m1.toarray().astype(np.uint8); prop = dn.mean(1); b0 = dn.sum(0, dtype=np.int64); z0 = np.clip(f.norm.isf(np.clip(np.cumsum(f.poisson_binomial(prop)[::-1])[::-1], np.finfo(float).tiny, 1.0)), 0, None); first = {}; [first.setdefault(study[i], names.index(paper[i])) for i in ids]
        for lv, nm in ((3, "confirmed"), (2, "conf_prob")):
            G = nx.Graph([(first[r.study_a], first[r.study_b]) for r in S[(S.project == pr) & (S["level"] >= lv)].itertuples() if r.study_a in st and r.study_b in st]); comps = [sorted(c) for c in nx.connected_components(G) if len(c) > 1]
            if not comps: continue
            def merge(gs):
                c = b0.copy(); pp = [np.delete(prop, [i for g in gs for i in g])]
                for g in gs: h = dn[g].sum(0, dtype=np.int64); c -= h - (h > 0); pp.append([(h > 0).mean()])
                return r2_of(b0, z0, c, np.concatenate(pp))
            real = merge(comps); inn = [i for g in comps for i in g]; near = {i: [j for j in np.argsort(np.abs(prop - prop[i])) if j not in inn][:10] for i in inn}; nl = []
            for _ in range(D):
                used, gs = set(), []
                for g in comps:
                    q = []
                    for i in g: o = [j for j in near[i] if j not in used] or [j for j in range(len(names)) if j not in used]; j = int(rng.choice(o)); used.add(j); q.append(j)
                    gs.append(q)
                nl.append(merge(gs))
            out.append(dict(project=pr, target=tg, bound=nm, coverage_in_groups=np.median(prop[inn]), coverage_all=np.median(prop), r2=real, matched_null_median=np.median(nl), matched_null_p5=np.quantile(nl, .05), p_matched=(1 + sum(x <= real for x in nl)) / (D + 1), draws=D))
o = pd.DataFrame(out); o.to_csv(ROOT / "tables/refit_size_matched.csv", index=False)
for b, g in o.groupby("bound"): print(b, "targets", len(g), "below size-matched 5th pct", int((g.p_matched <= .05).sum()), "| coverage in groups vs all (median ratio)", round((g.coverage_in_groups / g.coverage_all).median(), 2))
