"""Layer 1. Which analyses inside one gold entry come from the same people?
Two bounds. strict: same n and no sign of a separate group (hand-checked list below). paper: everything in the entry.
Entries that hold two different papers are split."""
import json, re
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; N = Path("/home/user/neurometabench/data"); t = pd.read_csv(N / "selected_targets.csv")
# hand-checked from contrast names: regex -> label, first match wins, unmatched analyses form the remaining group
SPLIT = {"17566768": [("control", "HC")], "18358744": [("girls", "girls")], "18460331": [("^F>N, control$", "HC")], "20571434": [("placebo", "placebo")], "21952129": [("anorexic", "AN")],
         "22684096": [("^F>N, HC$", "HC"), ("^F>N, BN", "BN")], "18295984": [("controls", "HC")], "20877644": [("controls", "HC")], "25277841": [("controls", "HC"), ("gamblers", "PG")],
         "24782800": [("older", "older")], "16983390": [("Depressed", "MDD")], "8670634": [("3-Back", "exp2"), ("2-Back", "exp3")], "18439411": [("Exp 1", "exp1")],
         "29330483": [("Bisexual", "bi"), ("Heterosexual", "het")], "24179800": [("Polysubstance", "poly")], "29881337": [("severe", "severe")]}
# gold entries that hold two different papers under one PMID (tables/gold_record_notes.csv): split by n, never merged
TWO = {"20731627", "23352851", "30991248", "9175134", "11697945", "15165354", "10195114", "11170809", "Garavan 2000"}
rows = []
for p in sorted(set(t.project)):
    ss = json.loads((N / f"nimads/{p}/merged/nimads_studyset.json").read_text())
    for s in ss["studies"]:
        for a in s["analyses"]:
            n = ",".join(map(str, (a.get("metadata") or {}).get("sample_sizes") or [])); g = n
            for rx, lab in SPLIT.get(s["id"], []):
                if re.search(rx, a["name"], re.I): g = f"{n}:{lab}"; break
            rows.append(dict(project=p, study_id=s["id"], analysis_id=a["id"], name=a["name"][:120], n=n, strict_group=f"{s['id']}|{g}", paper_group=f"{s['id']}|{n}" if s["id"] in TWO else s["id"]))
d = pd.DataFrame(rows); d.to_csv(ROOT / "tables/within_paper_groups.csv", index=False)
print(d.groupby("project").agg(analyses=("analysis_id", "size"), strict=("strict_group", "nunique"), papers=("paper_group", "nunique")))
