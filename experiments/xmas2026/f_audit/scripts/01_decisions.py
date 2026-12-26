"""Collect every decision of a run, the expert answer for it, and truth-free features. -> work/dec_<p>__<r>.pkl"""
import csv, json, pickle, re, sys, warnings, logging, collections
import numpy as np
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import auditlib as al
import compare_analyses_to_benchmark as cab
import nmb_mapping
from benchmark_exclusions import is_excluded

HEDGE = re.compile(r"\b(however|although|unclear|ambigu\w*|borderline|not explicitly|may|might|appears?|likely|uncertain|limited|but)\b", re.I)


def J(p):
    return json.loads(p.read_text())


def gold_by_paper(p):
    ss = J(al.NMB / f"nimads/{p}/merged/nimads_studyset.json")
    an = J(al.NMB / f"nimads/{p}/merged/nimads_annotation.json"); an = an[0] if isinstance(an, list) else an
    member = {n["analysis"]: {k for k, v in n["note"].items() if v is True} for n in an["notes"]}
    g = collections.defaultdict(list)
    for s in ss["studies"]:
        for pm in {x.strip() for x in str(s["id"]).split(",")}:
            g[pm] += [a for a in s["analyses"] if a["points"]]
    return ss, g, member


def match_dementia(auto, gold):
    """Pooled expert entries: a pipeline analysis matches if >= 50% of its foci are within 2 mm of the entry."""
    out = {}
    for pm, al_ in auto.items():
        for a in al_:
            P = np.array(a["points"], float)
            if not len(P):
                continue
            best = None
            for ga in gold.get(pm, []):
                G = np.array([q["coordinates"] for q in ga["points"]], float)
                for V in (G, np.array(cab.convert_coords_talairach_to_mni(G.tolist())), np.array(cab.convert_coords_mni_to_talairach(G.tolist()))):
                    f = (np.sqrt(((P[:, None] - V[None]) ** 2).sum(-1)).min(1) <= 2.0).mean()
                    if f >= .5 and (best is None or f > best[1]):
                        best = (ga["id"], f)
            if best:
                out[a["analysis_id"]] = (best[0], "accepted")
    return out


def collect(p, r):
    b = al.ROOT / f"projects/{p}/{r}/outputs"
    ss = J(b / "nimads_studyset.json"); an = J(b / "nimads_annotation.json"); an = an[0] if isinstance(an, list) else an
    pairs = [(m, a) for m, a in nmb_mapping.load_mapping_pairs(al.ROOT / f"projects/{p}/nmb_mappings.json") if not is_excluded(p, m)]
    note = {n["analysis"]: n["note"] for n in an["notes"]}
    gss, gold, member = gold_by_paper(p)
    auto = {}
    for s in ss["studies"]:
        auto[str(s["pmid"])] = [dict(index=i, analysis_id=a["id"], name=a["name"] or f"analysis_{i}", points=cab.parse_points(a["points"]))
                                for i, a in enumerate(s["analyses"]) if a["id"] in note]
    if p == "dementia":
        match = match_dementia(auto, gold)
    else:
        man, names = cab.load_manual_analyses_overall(al.NMB / f"nimads/{p}")
        mr = cab.build_match_results_overall(man, names, {k: v for k, v in auto.items() if v},
                                             cab.DEFAULT_COORD_ACCEPT_OVERRIDE_THRESHOLD, "match_best_space", 1.0)
        match = {e["best_auto_analysis_id"]: (e["manual_analysis_id"], e["match_status"]) for d in mr["pmids"].values()
                 for e in d["manual_analyses"] if e["match_status"] in ("accepted", "uncertain")}
    ft = {x["study_id"]: x for x in J(b / "fulltext_screening_results.json")["screening_results"]}
    ab = {x["study_id"]: x for x in J(b / "abstract_screening_results.json")["screening_results"]}
    meta = {s["pmid"]: s for s in J(b / "search_results.json")["studies"]}
    mp = nmb_mapping.load_meta_pmid(al.ROOT / f"projects/{p}/nmb_mappings.json")
    listed = {x["study_pmid"] for x in csv.DictReader(open(al.NMB / "included_studies.csv")) if x["meta_pmid"] == mp}
    pool = {x["study_pmid"] for x in csv.DictReader(open(al.NMB / "all_studies.csv")) if x["meta_pmid"] == mp}
    reason = collections.defaultdict(dict)
    for x in J(b / "annotation_results.json"):
        reason[x["analysis_id"]][x["annotation_name"]] = (bool(x["include"]), x["reasoning"] or "", len(x["inclusion_criteria_applied"] or []), len(x["exclusion_criteria_applied"] or []))

    def year(pm):
        m = re.search(r"(19|20)\d\d", str((meta.get(pm) or {}).get("publication_date") or "")); return int(m.group()) if m else None
    gy = [y for y in (year(x) for x in gold) if y]
    studies = {}
    for pm, x in ft.items():
        if x["decision"] not in ("included_fulltext", "excluded_fulltext"):
            continue
        y = year(pm)
        studies[pm] = dict(included=x["decision"] == "included_fulltext", conf=x["confidence"], conf_ab=(ab.get(pm) or {}).get("confidence"),
                           reason=x["reason"] or "", hedge=len(HEDGE.findall(x["reason"] or "")), n_inc=len(x["inclusion_criteria_applied"] or []),
                           n_exc=len(x["exclusion_criteria_applied"] or []), year=y, title=(meta.get(pm) or {}).get("title"),
                           analyses=[a["analysis_id"] for a in auto.get(pm, []) if a["points"]],
                           in_gold=pm in gold, listed=pm in listed, pool=pm in pool, in_window=bool(y and min(gy) <= y <= max(gy)))
    out = dict(project=p, run=r, pairs=pairs, studies=studies, match=match,
               note={a: {c for _, c in pairs if v.get(c) is True} for a, v in note.items()},
               nfoci={a["analysis_id"]: len(a["points"]) for v in auto.values() for a in v},
               aname={a["analysis_id"]: a["name"] for v in auto.values() for a in v},
               gold={pm: [a["id"] for a in v] for pm, v in gold.items()}, member=member, reason=dict(reason))
    pickle.dump(out, open(al.BET / f"work/dec_{p}__{r}.pkl", "wb"))
    mg = sum(1 for a in match if a.split("_analysis")[0] in studies)
    print(p, r, "studies", len(studies), "incl", sum(s["included"] for s in studies.values()), "excl w/ coords", sum(bool(s["analyses"]) and not s["included"] for s in studies.values()),
          "| matched analyses", len(match), mg, "| gold analyses in pool", sum(len(v) for k, v in out["gold"].items() if k in studies), "| gold years", min(gy), max(gy), flush=True)


if __name__ == "__main__":
    todo = sys.argv[1:] or [f"{p}:{r}" for d in (al.INITIAL, al.UNTUNED) for p, r in d.items()]
    for j in dict.fromkeys(todo):
        p, r = j.split(":")
        if not (al.BET / f"work/dec_{p}__{r}.pkl").exists():
            collect(p, r)
