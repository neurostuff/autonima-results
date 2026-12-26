"""Counts only: papers per target, pipeline papers, overlap. Also resolves expert ids that are not PMIDs.

An expert study without a PMID is matched to a pipeline paper only if at least half of its foci (and
at least 3) appear in that paper, and the first author's surname agrees, within 4 mm (either raw or after the lab's Talairach->MNI shift is
undone by the tolerance; the expert foci are tried as given and converted either way). No map outcome is computed here.
"""
import csv
import numpy as np
import core as c
from nimare.utils import mni2tal, tal2mni

rows = []
for project in sorted({p for p, _ in c.targets()}):
    ss = c._load(c.NMB / f"data/nimads/{project}/merged/nimads_studyset.json")
    odd = [s for s in ss["studies"] if not str(s["id"]).isdigit()]
    if not odd:
        continue
    cand = {}
    for d in sorted((c.ROOT / f"projects/{project}").glob("v*/outputs/nimads_studyset.json")):
        for s in c._load(d)["studies"]:
            pts = [q["coordinates"] for a in s["analyses"] for q in a["points"]]
            pts = [x for x in pts if x and len(x) == 3 and all(v is not None for v in x)]
            if pts:
                cand.setdefault(str(s["id"]), []).append((s.get("authors") or "", np.array(pts, float)))
    for s in odd:
        mine = np.array([q["coordinates"] for a in s["analyses"] for q in a["points"]], float)
        variants = [mine, tal2mni(mine), mni2tal(mine)]
        best = (0, "", "")
        for pid, versions in cand.items():
            for au, pts in versions:
                hit = max((np.linalg.norm(x[:, None] - pts[None], axis=2).min(1) <= 4).mean() for x in variants)
                if hit > best[0]:
                    best = (hit, pid, au.split(",")[0])
        surname = s["name"].replace(",", " ").split()[0].split(")")[-1].lower()
        ok = best[0] >= 0.5 and best[0] * len(mine) >= 3 and surname in best[2].lower().split()
        rows.append(dict(project=project, expert_id=s["id"], expert_name=s["name"], n_foci=len(mine),
                         best_share=round(float(best[0]), 3), best_pmid=best[1], best_first_author=best[2], pmid=best[1] if ok else ""))
        print(rows[-1])
with open(c.BET / "tables/expert_id_aliases.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
