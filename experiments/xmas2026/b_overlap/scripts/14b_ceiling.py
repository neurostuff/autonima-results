"""Stress test, added 2026-12-26 after the main results: the overlap count is a floor, so what if EVERY pair we could not decide shares its people?
Counts samples, refits the maps, and reruns the paper-level simulation with that structure. An upper bound, not an estimate. Cached per target."""
import runpy, sys, warnings
import networkx as nx, numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore"); HERE = Path(__file__).resolve().parent; NS = int(sys.argv[1]); only = sys.argv[2:]
sys.path.insert(0, str(HERE)); from ovlib import *
sys.argv = ["14", "1", "none"]; m = runpy.run_path(str(HERE / "14_simulate_error.py")); SIM = m["ORD"]
W = pd.read_csv(ROOT / "tables/within_paper_groups.csv", dtype=str); S = pd.read_csv(ROOT / "work/pairs/study_pairs.csv", dtype={"study_a": str, "study_b": str}); S = S[S.verdict.isin(["overlap", "cannot_tell"])]; D = ROOT / "work/ceiling"; D.mkdir(exist_ok=True)
for pr, tg in T[["project", "target"]].drop_duplicates().itertuples(index=False):
    out_f = D / f"{pr}__{tg}.csv"
    if out_f.exists() or (only and pr not in only): continue
    L = lib(pr); w = W[W.project == pr]; paper = dict(zip(w.analysis_id, w.paper_group)); study = dict(zip(w.analysis_id, w.study_id)); ids = L.valid(f.load_annotation_ids(annot(pr), tg)); names = list(dict.fromkeys(paper[i] for i in ids)); first = {}; [first.setdefault(study[i], paper[i]) for i in ids]
    G = nx.Graph(); G.add_nodes_from(names); G.add_edges_from((first[a], first[b]) for a, b in S[S.project == pr][["study_a", "study_b"]].values if a in first and b in first); comp = {x: i for i, c in enumerate(nx.connected_components(G)) for x in c}
    base = L.fit(ids, paper); row = dict(project=pr, target=tg, papers=len(names), samples_ceiling=len(set(comp.values())), largest_group=max(map(len, nx.connected_components(G)))) | compare(base, L.fit(ids, {i: comp[paper[i]] for i in ids}))
    if (pr, tg) in SIM:
        ss = f.load_json(N / f"nimads/{pr}/merged/nimads_studyset.json"); n = {a["id"]: len(a["points"]) for s in ss["studies"] for a in s["analyses"]}; pf = [sum(n[i] for i in dict.fromkeys(ids) if paper[i] == p) for p in names]; lab = [comp[p] for p in names]; rng = np.random.default_rng(21); rho = m["solve"](pf, lab, m["KX"], rng); hit = 0
        for _ in range(NS): e, x = m["simulate"](pf, lab, rho, rng); hit += m["fdr_any"](m["rows_of"](e, x, len(pf)))[0]
        row |= dict(sims=NS, fwer_ceiling=hit / NS, kappa=m["KX"], rho=rho)
    pd.DataFrame([row]).to_csv(out_f, index=False); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
o = pd.concat([pd.read_csv(p) for p in sorted(D.glob("*.csv"))]); o.to_csv(ROOT / "tables/ceiling.csv", index=False); print(len(o), "targets | r2 median", round(o.r2.median(), 3), "min", round(o.r2.min(), 3), "| dice median", round(o.dice.median(), 3), "| samples/papers median", round((o.samples_ceiling / o.papers).median(), 3), "| FWER median", round(o.fwer_ceiling.median(), 4), "pooled", round(o.fwer_ceiling.mean(), 4), "max", round(o.fwer_ceiling.max(), 4))
