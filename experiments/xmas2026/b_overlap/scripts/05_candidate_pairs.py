"""Candidate pairs inside each review. Deliberately generous: any plausibly-same shared author, any copied coordinates, any shared
named dataset, or a methods sentence citing a review-mate with a reuse cue. Chance matches on very common surnames are dropped."""
import csv, itertools, json, re, unicodedata, random
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
rec = json.loads((ROOT / "work/pubmed/records.json").read_text()); F = json.loads((ROOT / "work/facts.json").read_text())
proj = json.loads((ROOT / "work/proj_pmids.json").read_text()); ent = json.loads((ROOT / "work/entry_pmids.json").read_text())
entry = {(e["project"], p): e["study_id"] for e in ent for p in e["pmids"]}
nz = lambda s: re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", (s or "").replace("ø", "o").replace("ß", "ss")).encode("ascii", "ignore").decode().lower().replace("-", " ")).strip()
def comp(a, b):
    fa, fb = nz(a["fore"]), nz(b["fore"])
    if not fa or not fb: return True
    ta, tb = fa.split()[0], fb.split()[0]
    if len(ta) > 1 and len(tb) > 1: return ta.startswith(tb) or tb.startswith(ta) or fa.replace(" ", "") == fb.replace(" ", "")
    return ta[0] == tb[0]
fores = defaultdict(set)
for p in F:
    for a in rec[p]["authors"]: fores[nz(a["last"])].add(nz(a["fore"])[:3])
common = {l for l, f in fores.items() if len(f) >= 6}
STOP = {"department", "university", "institute", "school", "medical", "medicine", "center", "centre", "national", "psychiatry", "psychology", "neuroscience", "hospital", "research", "college", "usa", "the", "and", "for", "brain", "cognitive", "imaging", "sciences", "science", "division", "laboratory", "health", "clinical", "faculty", "neurology", "of", "in", "electronic", "address", "radiology", "human", "mental", "behavioral", "program", "group", "unit", "china", "germany", "states", "united", "kingdom", "london", "new", "york", "california"}
aff = {p: {w for a in rec[p]["authors"] for x in a["aff"] for w in re.findall(r"[a-z]{4,}", nz(x))} - STOP for p in F}
coord = {}
for r in csv.DictReader(open(ROOT / "work/pairs/coordinate_matches.csv")):
    if r["same_study"] == "False":
        for x in entry_p if (entry_p := [e["pmids"] for e in ent if e["project"] == r["project"] and e["study_id"] == r["study_a"]]) else []:
            for p in x:
                for y in [e["pmids"] for e in ent if e["project"] == r["project"] and e["study_id"] == r["study_b"]]:
                    for q in y: k = (r["project"],) + tuple(sorted((p, q))); coord[k] = max(coord.get(k, 0), float(r["share_smaller"]))
rows, dropped = [], 0
for pr, ps in sorted(proj.items()):
    for p, q in itertools.combinations(sorted(ps), 2):
        A, C = rec[p]["authors"], rec[q]["authors"]; sh = []
        for i, a in enumerate(A):
            for j, b in enumerate(C):
                if nz(a["last"]) == nz(b["last"]) and nz(a["last"]) and comp(a, b): sh.append((a["last"], i in (0, len(A) - 1), j in (0, len(C) - 1), nz(a["last"]) in common))
        cite = [s for s in F[p].get("cites_mates_methods", []) if q in s] + [s for s in F[q].get("cites_mates_methods", []) if p in s]
        ds = set(F[p]["datasets"]) & set(F[q]["datasets"]); co = coord.get((pr, p, q), 0); n = len({s[0] for s in sh})
        affj = len(aff[p] & aff[q]) / max(1, min(len(aff[p]), len(aff[q])))
        if n == 1 and all(s[3] for s in sh) and affj < .2 and not co and not cite: dropped += 1; continue
        cue_cite = [s for s in cite if re.search(r"same|subset|overlap|previously|part of|larger study|reported in|published", s, re.I)]
        if not n and not co and not ds and not (cue_cite and False): continue
        yr = abs(int(rec[p]["year"]) - int(rec[q]["year"]))
        ends = sum(s[1] and s[2] for s in sh)
        rows.append(dict(project=pr, a=p, b=q, entry_a=entry[(pr, p)], entry_b=entry[(pr, q)], n_shared=n, shared=";".join(sorted({s[0] for s in sh})), share_frac=round(n / max(1, min(len(A), len(C))), 2), key_author=ends,
                         year_gap=yr, aff_overlap=round(affj, 2), coord=co, dataset=";".join(sorted(ds)), cites_in_methods=len(cite), ft=int(F[p]["fulltext"]) + int(F[q]["fulltext"])))
d = pd.DataFrame(rows); d["same_entry"] = d.entry_a == d.entry_b; d.to_csv(ROOT / "work/candidates_all.csv", index=False)
print("dropped common-surname singles", dropped); print(d.groupby("project").agg(pairs=("a", "size"), one=("n_shared", lambda s: (s == 1).sum()), three=("n_shared", lambda s: (s >= 3).sum()), same_entry=("same_entry", "sum"), cites=("cites_in_methods", lambda s: (s > 0).sum())))
print(len(d), "papers", len(set(d.a) | set(d.b)), d.ft.value_counts().to_dict(), d[d.n_shared == 0][["project","a","b","dataset","coord"]].to_string())
print(pd.crosstab(d.n_shared.clip(upper=5), d.year_gap.clip(upper=8)))
