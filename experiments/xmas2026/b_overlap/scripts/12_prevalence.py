"""Hidden controls, agreement, final verdicts (with third-read overrides), prevalence, and k -> papers -> samples for every target."""
import json, glob, itertools
from pathlib import Path
import networkx as nx, numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score as ck
ROOT = Path(__file__).resolve().parents[1]; N = Path("/home/user/neurometabench/data")
P = pd.read_csv(ROOT / "work/adjudicated_raw.csv", dtype=str); F = json.loads((ROOT / "work/facts.json").read_text())
A = {x["pair_id"]: x for f in sorted(glob.glob(str(ROOT / "work/adjudication/out/*.json"))) for x in json.load(open(f))["pairs"]}
# --- third read (by hand). Reasons are kept in the table.
TR = json.loads((ROOT / "work/pairs/third_read.json").read_text()); OV = {(x["a"], x["b"]): (x["verdict"], x["confidence"], x["why"]) for x in TR["overrides"]}  # pair ids stay out of the public folder
P["note3"] = ""
for i, r in P.iterrows():
    if (r.a, r.b) in OV: P.loc[i, ["verdict", "confidence", "note3"]] = OV[(r.a, r.b)]
lev = lambda v, c: {"confirmed": 3, "probable": 2, "weak": 1}[c] if v in ("same", "partial") else 0
P["level"] = [lev(v, c) for v, c in zip(P.verdict, P.confidence)]; P["fulltexts"] = [int(F[a]["fulltext"]) + int(F[b]["fulltext"]) for a, b in zip(P.a, P.b)]
for k in ("basis", "shared_people", "disclosed", "note"): P[k] = [A[i].get(k) for i in P.pair_id]
P["evidence"] = [" // ".join(f"{e['pmid']} [{e['field']}]: {e['quote']}" for e in A[i].get("evidence", [])) for i in P.pair_id]
P[["pair_id", "project", "role", "a", "b", "entry_a", "entry_b", "n_shared", "fulltexts", "verdict", "confidence", "basis", "shared_people", "disclosed", "note", "note3", "evidence", "verdict2", "confidence2"]].to_csv(ROOT / "work/pairs/adjudicated_pairs.csv", index=False)
res = {}
# --- controls and agreement
c = P[P.role == "dementia_expert_merged"]; res["expert_merged_controls"] = dict(n=len(c), confirmed=int((c.level == 3).sum()), confirmed_or_probable=int((c.level >= 2).sum()), any_overlap=int((c.level >= 1).sum()), cannot_tell=int((c.verdict == "cannot_tell").sum()), different=int((c.verdict == "different").sum()))
c = P[P.role == "no_shared_author"]; res["no_shared_author_controls"] = dict(n=len(c), any_overlap=int((c.level >= 1).sum()))
B = P[P.verdict2.notna()]; three = lambda v: v.replace({"same": "overlap", "partial": "overlap"}); l1 = pd.Series([lev(A[i]["verdict"], A[i]["confidence"]) for i in B.pair_id]); l2 = pd.Series([lev(v, z) for v, z in zip(B.verdict2, B.confidence2)]); v1 = pd.Series([A[i]["verdict"] for i in B.pair_id])
res["blind_second_read"] = dict(n=len(B), agree_3class=float((three(v1).values == three(B.verdict2).values).mean()), kappa_3class=ck(three(v1), three(B.verdict2)), kappa_confirmed_or_probable=ck(l1 >= 2, l2 >= 2), n_overlap_first=int((l1 >= 2).sum()), n_overlap_second=int((l2 >= 2).sum()), both=int(((l1 >= 2) & (l2 >= 2)).sum()))
# --- pair rates
t = P[P.role == "tier1"]; res["pair_rates_tier1"] = {k: dict(pairs=len(g), decidable=int((g.verdict != "cannot_tell").sum()), confirmed=int((g.level == 3).sum()), confirmed_or_probable=int((g.level >= 2).sum()), any=int((g.level >= 1).sum())) for k, g in {"all": t, "no_fulltext": t[t.fulltexts == 0], "one_fulltext": t[t.fulltexts == 1], "both_fulltext": t[t.fulltexts == 2]}.items()}
c = P[P.role == "tier2"]; res["single_minor_author_pairs"] = dict(sampled=len(c), any_overlap=int((c.level >= 1).sum()), population=int((pd.read_csv(ROOT / "work/candidates_all.csv").shape[0]) - len(t) - 324))
o = P[(P.level >= 2) & (P.role != "dementia_expert_merged")]; res["disclosure"] = {f"level{l}": P[(P.level == l) & (P.role != "dementia_expert_merged")].disclosed.value_counts().to_dict() for l in (3, 2)}
# --- study level
U = pd.read_csv(ROOT / "tables/universe_studies.csv", dtype=str).query("in_target == 'True'")
E = [(r.project, r.entry_a, r.entry_b, r.level) for r in P.itertuples() if r.entry_a != r.entry_b and r.role != "no_shared_author" and r.level > 0]
E += [(x["project"], x["study_a"], x["study_b"], x["level"]) for x in TR["added"]]  # one entry has no PubMed record; found through identical foci
S = pd.DataFrame(E, columns=["project", "study_a", "study_b", "level"]).groupby(["project", "study_a", "study_b"], as_index=False)["level"].max(); S["confidence"] = S.level.map({3: "confirmed", 2: "probable", 1: "weak"})
allp = P[P.entry_a != P.entry_b].groupby(["project", "entry_a", "entry_b"]).agg(verdict=("verdict", lambda v: "overlap" if v.isin(["same", "partial"]).any() else "cannot_tell" if (v == "cannot_tell").any() else "different")).reset_index().rename(columns={"entry_a": "study_a", "entry_b": "study_b"})
allp = allp.merge(S, how="outer", on=["project", "study_a", "study_b"]); allp["verdict"] = allp.verdict.fillna("overlap"); allp.loc[allp.verdict == "overlap", "verdict"] = "overlap"; allp.to_csv(ROOT / "work/pairs/study_pairs.csv", index=False)
sim = allp.assign(confidence=allp.confidence.fillna("na")); sim["verdict"] = np.where(sim.verdict == "overlap", "partial", sim.verdict); sim.to_csv(ROOT / "work/pairs/adjudicated_study_pairs.csv", index=False)
for l in (3, 2, 1): U[f"ov{l}"] = [any(r.project == p and i in (r.study_a, r.study_b) and r.level >= l for r in S.itertuples()) for p, i in zip(U.project, U.study_id)]
rng = np.random.default_rng(0); G = {p: g[["ov3", "ov2", "ov1"]].values for p, g in U.groupby("project")}; ps = list(G)
bs = np.array([np.vstack([g[rng.integers(0, len(g), len(g))] for g in (G[ps[j]] for j in rng.integers(0, len(ps), len(ps)))]).mean(0) for _ in range(5000)])
res["prevalence"] = {n: dict(studies=int(U[c].sum()), of=len(U), share=float(U[c].mean()), ci=np.quantile(bs[:, i], [.025, .975]).tolist()) for i, (n, c) in enumerate((("confirmed", "ov3"), ("confirmed_or_probable", "ov2"), ("with_weak", "ov1")))}
fx = U.assign(ft=[any(F.get(p, {}).get("fulltext") for p in s.split(";")) for s in U.pmids]); res["prevalence_by_own_fulltext"] = {str(k): dict(n=len(g), confirmed=float(g.ov3.mean()), confirmed_or_probable=float(g.ov2.mean()), with_weak=float(g.ov1.mean())) for k, g in fx.groupby("ft")}
pr = U.groupby("project").agg(studies=("ov3", "size"), confirmed=("ov3", "sum"), conf_prob=("ov2", "sum"), with_weak=("ov1", "sum")); pr["share_confirmed"] = pr.confirmed / pr.studies; pr["share_conf_prob"] = pr.conf_prob / pr.studies; pr.to_csv(ROOT / "tables/prevalence_by_review.csv")
# --- k -> papers -> samples per target
W = pd.read_csv(ROOT / "tables/within_paper_groups.csv", dtype=str); T = pd.read_csv(N / "selected_targets.csv"); rows = []
for p in sorted(set(T.project)):
    an = json.loads((N / f"nimads/{p}/merged/nimads_annotation.json").read_text()); an = an[0] if isinstance(an, list) else an; w = W[W.project == p].set_index("analysis_id")
    ss = json.loads((N / f"nimads/{p}/merged/nimads_studyset.json").read_text()); ok = {a["id"] for s in ss["studies"] for a in s["analyses"] if a["points"]}
    for tg in T[T.project == p].target:
        ids = [n["analysis"] for n in an["notes"] if n["note"].get(tg) and n["analysis"] in ok]; g = w.loc[ids]; row = dict(project=p, target=tg, k_contrasts=len(ids), k_same_people_strict=g.strict_group.nunique(), k_papers=g.paper_group.nunique(), max_contrasts_per_paper=int(g.paper_group.value_counts().max())); st = set(g.study_id)
        for l, nm in ((3, "samples_confirmed"), (2, "samples_conf_prob"), (1, "samples_with_weak")):
            Q = nx.Graph(); Q.add_nodes_from(g.study_id); Q.add_edges_from((r.study_a, r.study_b) for r in S.itertuples() if r.project == p and r.level >= l and r.study_a in st and r.study_b in st)
            red = sum(len(z) - 1 for z in nx.connected_components(Q)); row[nm] = row["k_papers"] - red; row["papers_overlapping_" + nm.split("_", 1)[1]] = sum(len(z) for z in nx.connected_components(Q) if len(z) > 1)
        rows.append(row)
K = pd.DataFrame(rows); K.to_csv(ROOT / "tables/k_papers_samples.csv", index=False); (ROOT / "tables/prevalence.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1)); print(pr.round(3).to_string()); print(K.to_string())
