"""Precision and recall of overlap_check.py: against the adjudicated pairs, and against the dementia review authors' own groupings."""
import json, itertools
from pathlib import Path
import numpy as np, pandas as pd
import overlap_check as oc
ROOT = Path(__file__).resolve().parents[1]; NMB = Path("/home/user/neurometabench/data/nimads")
rec = json.loads((ROOT / "work/pubmed/records.json").read_text()); R = {p: dict(title=r["title"], abstract=r["abstract"], year=int(r["year"]) if r["year"] else None, doi=r["doi"], pmcid=r["pmcid"], authors=[dict(last=a["last"], fore=a["fore"], aff=a["aff"]) for a in r["authors"]]) for p, r in rec.items()}
proj = json.loads((ROOT / "work/proj_pmids.json").read_text()); ent = {(e["project"], p): e["study_id"] for e in json.loads((ROOT / "work/entry_pmids.json").read_text()) for p in e["pmids"]}; D = []
cache = ROOT / "work/xml"  # already downloaded; the tool would fetch the same files itself
for pr, ps in proj.items():
    ns, xyz = oc.studyset_info(NMB / pr / "merged/nimads_studyset.json") if pr != "dementia" else ({}, {})  # dementia entries bundle papers, so their data would give the answer away
    for ft in (False, True):
        rows = oc.check([p for p in ps], ns, xyz, use_fulltext=ft, cache=cache, records={p: (R[p] if (cache / f"{p}.xml").exists() else R[p] | {"pmcid": None}) for p in ps}); D += [r | dict(project=pr, fulltext=ft) for r in rows]
D = pd.DataFrame(D); D["key"] = ["|".join(sorted((a, b))) for a, b in zip(D.a, D.b)]
P = pd.read_csv(ROOT / "work/pairs/adjudicated_pairs.csv", dtype=str); P["key"] = ["|".join(sorted((a, b))) for a, b in zip(P.a, P.b)]; lv = {"confirmed": 3, "probable": 2, "weak": 1}
P["lv"] = [lv[c] if v in ("same", "partial") else 0 for v, c in zip(P.verdict, P.confidence)]; out = []
for ft in (False, True):
    s = D[D.fulltext == ft].drop_duplicates("key").set_index("key").score; Q = P[(P.role.isin(["tier1", "tier2"]))].copy(); Q["score"] = Q.key.map(s).fillna(0)
    w = np.where(Q.role == "tier2", (628) / 120, 1.0)  # tier 2 was a 120-pair sample of 628
    for name, thr in (("high", 6), ("medium", 4), ("low", .01)):
        f = Q.score >= thr; pos = Q.lv >= 2; dec = (Q.verdict != "cannot_tell")
        out.append(dict(test="adjudicated pairs", fulltext=ft, level=name, flagged=int(round(w[f].sum())), true=int((f & pos).sum()), precision_all=(w * (f & pos)).sum() / w[f].sum(), precision_decidable=(w * (f & pos)).sum() / w[f & dec].sum(), recall=(f & pos).sum() / pos.sum(), recall_confirmed=(f & (Q.lv == 3)).sum() / (Q.lv == 3).sum(), positives=int(pos.sum())))
    ps = proj["dementia"]; E = pd.DataFrame([dict(key="|".join(sorted(k)), same=ent[("dementia", k[0])] == ent[("dementia", k[1])]) for k in itertools.combinations(ps, 2)]); E["score"] = E.key.map(s).fillna(0)
    for name, thr in (("high", 6), ("medium", 4), ("low", .01)):
        f = E.score >= thr; out.append(dict(test="dementia authors' own groups", fulltext=ft, level=name, flagged=int(f.sum()), true=int((f & E.same).sum()), precision_all=(f & E.same).sum() / max(1, f.sum()), recall=(f & E.same).sum() / E.same.sum(), positives=int(E.same.sum())))
o = pd.DataFrame(out); o.to_csv(ROOT / "tables/detector_score.csv", index=False); print(o.round(3).to_string()); D[D.level != "low"].drop(columns="key").assign(reasons=lambda x: x.reasons.str.replace(r"(shared authors?) \([^)]*\)", r"\1", regex=True)).to_csv(ROOT / "work/pairs/detector_flags.csv", index=False)
Q = P[P.role.isin(["tier1", "tier2"])].copy(); s = D[D.fulltext == True].drop_duplicates("key").set_index("key"); Q["score"] = Q.key.map(s.score).fillna(0); print(Q[(Q.lv >= 2) & (Q.score < 4)][["project", "a", "b", "verdict", "confidence", "score"]].to_string())
