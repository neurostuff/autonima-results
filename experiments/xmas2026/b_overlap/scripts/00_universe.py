"""Universe of studies: one row per gold studyset entry, plus one row per PMID (dementia entries hold several)."""
import json, re
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; NMB = Path("/home/user/neurometabench/data")
t = pd.read_csv(NMB / "selected_targets.csv"); rows = []
def valid(a): return any(all(isinstance(v, (int, float)) for v in (p.get("coordinates") or [])) and len(p.get("coordinates") or []) == 3 for p in a["points"])
for p in sorted(set(t.project)):
    ss = json.loads((NMB / f"nimads/{p}/merged/nimads_studyset.json").read_text())
    an = json.loads((NMB / f"nimads/{p}/merged/nimads_annotation.json").read_text())
    an = an[0] if isinstance(an, list) else an
    note = {n["analysis"]: n["note"] for n in an["notes"]}
    targets = t[t.project == p].target.tolist()
    for s in ss["studies"]:
        used = [x for x in targets if any(note.get(a["id"], {}).get(x) and valid(a) for a in s["analyses"])]
        raw = (s.get("metadata") or {}).get("pmids")  # only dementia bundles several papers into one entry
        pm = [q.strip() for q in re.split(r"[,;]\s*", raw)] if raw else [s["id"]]
        rows.append(dict(project=p, study_id=s["id"], name=s["name"], pmids=";".join(dict.fromkeys(pm)), n_analyses=len(s["analyses"]),
                         n_foci=sum(len(a["points"]) for a in s["analyses"]), in_target=bool(used), targets=";".join(used),
                         sample_sizes=";".join(sorted({str(x) for a in s["analyses"] for x in ((a.get("metadata") or {}).get("sample_sizes") or [])}))))
d = pd.DataFrame(rows); d.to_csv(ROOT / "tables/universe_studies.csv", index=False)
q = d.assign(pmid=d.pmids.str.split(";")).explode("pmid")[["project", "study_id", "pmid", "name", "in_target"]]
q.to_csv(ROOT / "tables/universe_pmids.csv", index=False)
print(d.groupby("project").agg(studies=("study_id", "size"), in_target=("in_target", "sum"), analyses=("n_analyses", "sum")))
print("unique pmids", q.pmid.nunique(), "non-numeric", sorted(q[~q.pmid.str.fullmatch(r"\d+")].pmid.unique())[:20])
