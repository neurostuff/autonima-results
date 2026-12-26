"""False-positive rate when nothing converges. Foci are uniform in the brain; each experiment keeps its real number of foci. A later experiment
from the same sample repeats a share of the sample's earlier foci (2 mm jitter), tuned so that pairwise similarity equals the measured kappa.
Outcome: does the FDR q<.05 map contain any voxel? Fit is MKDA (10 mm, Poisson-binomial null) on every second voxel of the 2 mm mask."""
import sys, warnings
import networkx as nx, numpy as np, pandas as pd
from ovlib import *
warnings.filterwarnings("ignore"); NS0 = int(sys.argv[1]); only = sys.argv[2:]
W = pd.read_csv(ROOT / "tables/within_paper_groups.csv", dtype=str); S = pd.read_csv(ROOT / "work/pairs/study_pairs.csv", dtype={"study_a": str, "study_b": str}); S = S[S.level.notna()]
M4 = BM[::2, ::2, ::2]; VX = np.argwhere(BM) * 2.0; IX = -np.ones(M4.shape, int); IX[M4] = np.arange(M4.sum()); NV = int(M4.sum())
OFFS = {}  # voxel parity -> 4 mm grid offsets within 10 mm of a focus sitting on a 2 mm voxel (NiMARE also snaps foci to voxels)
r = range(-3, 4)
for q in np.ndindex(2, 2, 2): OFFS[q] = np.array([(i, j, k) for i in r for j in r for k in r if (4 * i - 2 * q[0]) ** 2 + (4 * j - 2 * q[1]) ** 2 + (4 * k - 2 * q[2]) ** 2 <= 100])
PADX = np.full(tuple(np.array(M4.shape) + 8), -1); PADX[4:-4, 4:-4, 4:-4] = IX
def rows_of(exp, xyz, n):
    m = np.zeros(n * NV, bool); v = np.clip(np.round(xyz / 2).astype(int), 0, np.array(BM.shape) - 1); par = v % 2; base = v // 2 + 4; cl = par @ [4, 2, 1]
    for q, o in OFFS.items():
        i = np.flatnonzero(cl == np.dot(q, [4, 2, 1]))
        if len(i): g = base[i][:, None] + o[None]; k = PADX[g[..., 0], g[..., 1], g[..., 2]]; z = k >= 0; m[(np.broadcast_to(exp[i][:, None], k.shape)[z]) * NV + k[z]] = True
    return m.reshape(n, NV)
def fdr_any(m):
    n = len(m); c = m.sum(0); p = m.mean(1); pmf = f.poisson_binomial(p); tail = np.clip(np.cumsum(pmf[::-1])[::-1], 1e-300, 1); h = np.bincount(c, minlength=n + 1); ge = np.cumsum(h[::-1])[::-1]
    q = tail * NV / np.maximum(ge, 1); q[ge == 0] = 1; sig = q <= .05; return bool(sig.any()), int(h[np.argmax(sig):].sum()) if sig.any() else 0, float(ge[np.argmax(tail < .001)] / NV) if (tail < .001).any() else 0.
def simulate(nf, sample, rho, rng):
    """nf foci per experiment; sample = label per experiment; share rho of each later experiment is copied from the sample's earlier foci."""
    ex, xs = [], []; pool = {}
    for i, k in enumerate(nf):
        x = VX[rng.integers(0, len(VX), k)].copy(); s = sample[i]
        if rho > 0 and s in pool:
            c = rng.random(k) < rho; y = pool[s]; x[c] = y[rng.integers(0, len(y), c.sum())] + rng.normal(0, 2, (c.sum(), 3))
        pool[s] = np.vstack([pool[s], x]) if s in pool else x; ex.append(np.full(k, i)); xs.append(x)
    return np.concatenate(ex), np.vstack(xs)
def sim_kappa(nf, sample, rho, rng):
    """kappa as in 10_similarity.py: baseline = the same foci against an unrelated set of the SAME size (without that, big papers look alike)."""
    nf, sample = np.asarray(nf), np.asarray(sample); vc = pd.Series(sample).value_counts(); keep = np.isin(sample, vc.index[vc > 1]); nf, sample = nf[keep], sample[keep]; h, b = [], []; reps = int(np.clip(1500 / (vc > 1).sum(), 10, 750)); groups = [np.flatnonzero(sample == s) for s in np.unique(sample)]
    near = lambda x, y: np.mean((((x[:, None] - y[None]) ** 2).sum(2)).min(1) <= 100)
    for _ in range(reps):
        e, x = simulate(nf, sample, rho, rng); X = [x[e == i] for i in range(len(nf))]; U = [VX[rng.integers(0, len(VX), k)] for k in nf]
        for g in groups: h.append(np.mean([near(X[i], X[j]) for i in g for j in g if i != j])); b.append(np.mean([near(X[i], U[j]) for i in g for j in g if i != j]))
    return (np.mean(h) - np.mean(b)) / (1 - np.mean(b))
def solve(nf, sample, k, rng):
    if k <= 0: return 0.
    gr = [0, .1, .2, .35, .5, .75, 1.]; v = [sim_kappa(nf, sample, r0, rng) for r0 in gr]; return float(np.interp(k, np.maximum.accumulate(v), gr))
K = pd.read_csv(ROOT / "tables/focus_similarity.csv").set_index("category").kappa; KW = K["same_paper_same_people"]; KX = K["cross_partial_confirmed"]
ORD = [("social", "all_merged"), ("social", "affiliation_merged"), ("cue_reactivity", "1_reward_neutral_2020_wbonly"), ("problem_solving", "global_calculationandvisuospatialandword_mni_final"), ("problem_solving", "calculation_mni_final"), ("executive_function", "all"), ("executive_function", "working_memory"), ("emotion_regulation_2022", "reappraisal"), ("decision_making", "rdm_july2019"), ("decision_making", "adm_july2019"), ("decision_making", "perceptual_dm_july2019"), ("dementia", "all"), ("vbm_of_ptsd", "nonptsdgtptsd_merged"), ("vbm_of_substance_use", "all_drug_classes")]
for pr, tg in ORD[::-1]:  # small targets first
    if only and f"{pr}/{tg}" not in only: continue
    out_f = ROOT / f"work/sim/{pr}__{tg}.csv"; out_f.parent.mkdir(exist_ok=True)
    if out_f.exists(): continue
    print('--', pr, tg, flush=True)
    ss = f.load_json(N / f"nimads/{pr}/merged/nimads_studyset.json"); nfoc = {a["id"]: len(a["points"]) for s in ss["studies"] for a in s["analyses"]}; ids = [i for i in dict.fromkeys(f.load_annotation_ids(annot(pr), tg)) if nfoc.get(i)]
    w = W[W.project == pr].set_index("analysis_id").loc[ids]; st = set(w.study_id); paper = w.paper_group.tolist(); nf = [nfoc[i] for i in ids]; pn = list(dict.fromkeys(paper)); pf = [sum(n for n, x in zip(nf, paper) if x == p) for p in pn]; sid = dict(zip(w.paper_group, w.study_id))
    def comp(lv):
        G = nx.Graph(); G.add_nodes_from(pn); first = {}; [first.setdefault(sid[p], p) for p in pn]; G.add_edges_from((first[r.study_a], first[r.study_b]) for r in S[(S.project == pr) & (S["level"] >= lv)].itertuples() if r.study_a in st and r.study_b in st); return {x: i for i, c in enumerate(nx.connected_components(G)) for x in c}
    c2, c1 = comp(2), comp(1); rng = np.random.default_rng(11); L2, L1 = [c2[p] for p in pn], [c1[p] for p in pn]; strict = w.strict_group.tolist(); out = []
    scen = [("paper-level, independent", pf, L2, 0., None), ("cross-paper only, measured similarity", pf, L2, KX, None), ("cross-paper only, incl. weak pairs", pf, L1, KX, None), ("cross-paper only, full duplication", pf, L2, 1., None),
            ("contrasts, independent", nf, strict, 0., None), ("within-paper, half measured", nf, strict, KW / 2, None), ("within-paper, measured similarity", nf, strict, KW, None), ("within-paper, measured, then merged by paper", nf, strict, KW, paper)]
    for nm, n_, lab, k, mg in scen:
        dup = len(set(lab)) < len(lab); rho = (1. if k == 1 else solve(n_, lab, k, rng)) if dup and k else 0.; got = sim_kappa(n_, lab, rho, rng) if rho else np.nan; a = []
        NS = NS0 if n_ is pf else NS0 // 2  # the bet's own scenarios (paper level) get the full number
        for _ in range(NS):
            e, x = simulate(n_, lab, rho, rng); num = len(n_)
            if mg is not None: u = {g: j for j, g in enumerate(dict.fromkeys(mg))}; e = np.array([u[g] for g in mg])[e]; num = len(u)
            a.append(fdr_any(rows_of(e, x, num)))
        a = np.array(a, float); out.append(dict(project=pr, target=tg, scenario=nm, experiments=len(n_) if mg is None else len(set(mg)), samples=len(set(lab)), kappa_target=k if dup else np.nan, kappa_reached=got, rho=rho, sims=NS, fwer=a[:, 0].mean(), sig_vox_when_any=a[a[:, 0] > 0, 1].mean() * 8 if a[:, 0].any() else 0, p001_rate=a[:, 2].mean())); print(pr[:9], tg[:18], nm, len(n_), "kappa %.3f rho %.2f FWER %.3f p<.001 rate %.5f" % (got, rho, a[:, 0].mean(), a[:, 2].mean()), flush=True)
    pd.DataFrame(out).to_csv(out_f, index=False)
