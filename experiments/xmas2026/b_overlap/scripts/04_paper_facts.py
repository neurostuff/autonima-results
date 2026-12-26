"""One fact sheet per paper: authors, affiliation, abstract, sample details (gold n, NeuroStore-extracted n/age), and, where open
access, the participants section, every sentence hinting at reuse, and every sentence that cites another paper in the same review."""
import csv, glob, json, re, unicodedata
from collections import defaultdict
from pathlib import Path
from lxml import etree
ROOT = Path(__file__).resolve().parents[1]; PR = Path("/home/user/autonima-results/projects")
rec = json.loads((ROOT / "work/pubmed/records.json").read_text())
res = json.loads((ROOT / "tables/resolved_name_only_entries.json").read_text())
fix = {(r["project"], r["study_id"]): r["correct_pmid"] for r in csv.DictReader(open(ROOT / "tables/gold_pmid_corrections.csv"))}
CUE = re.compile(r"(previous(ly)? (stud|report|publish|describ|sample|collected|work|dataset)|reported (elsewhere|previously|in (a|our|another))|described (elsewhere|previously)|published (elsewhere|previously)|same (participants|subjects|sample|patients|individuals|volunteers|cohort|data ?set|group of)|subset of|sub-?sample|overlap(ped|ping|s)?\b.{0,60}(participants|sample|subjects|data)|(participants|sample|subjects|data).{0,60}overlap|part of (a|an|the|our) (larger|ongoing|longitudinal|broader|previous|multi|bigger|parent|wider)|larger (study|project|trial|sample|cohort|investigation)|also (participated|took part|included in|been reported)|(had|have) (also )?(participated|taken part) in|drawn from|re-?analy[sz]|companion|parent study|data (from|of) (this|these|the) .{0,40}(have|has|were|was) (been )?(previously|already|also|published|reported)|separate (paper|report|publication|manuscript|article)|(our|a) (previous|earlier|prior|recent) (study|report|paper|publication|fMRI|experiment)|et al\.?,? ?(in press|submitted|under review))", re.I)
DATA = re.compile(r"\b(ADNI|Alzheimer's Disease Neuroimaging Initiative|Human Connectome Project|HCP|ABIDE|IMAGEN|UK Biobank|PPMI|FTLDNI|NIFD|NACC|OASIS|COBRE|1000 Functional Connectomes|ENIGMA|OpenfMRI|OpenNeuro|NKI[- ]Rockland|GENFI|BRAINS (cohort|database)|Philadelphia Neurodevelopmental|Vietnam Era Twin|TRACTS|IXI)\b")
def nz(s): return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", (s or "").replace("ø", "o")).encode("ascii", "ignore").decode().lower())
def tx(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip()
def sents(t): return re.split(r"(?<=[a-z0-9\)\]]{2}[.!?])\s+(?=[A-Z(])", t)
# --- NeuroStore-extracted sample facts, any run
ns = defaultdict(set)
for f in sorted(glob.glob(str(PR / "*/v*-ns-rec/outputs"))):
    m = {v.get("base_study_id"): p for p, v in json.loads(Path(f, "neurostore_record_analyses.json").read_text())["studies"].items()}
    for b, v in json.loads(Path(f, "neurostore_features.json").read_text())["papers"].items():
        p = m.get(b)
        if p not in rec: continue
        for an in v.get("studies", {}).values():
            for x in (an or {}).values():
                ft = (x or {}).get("features") or {}; g = ft.get("groups") or {}
                t = tuple(str(z) for z in (ft.get("n"), g.get("age_mean"), g.get("age_standard_deviation"), g.get("male_count"), g.get("female_count")) )
                if any(z not in ("None", "[]") for z in t): ns[p].add("n=%s age_mean=%s age_sd=%s male=%s female=%s" % t)
# --- which papers sit in which review
proj, gold = defaultdict(set), defaultdict(list); comp = defaultdict(list)
for u in csv.DictReader(open(ROOT / "tables/universe_studies.csv")):
    if u["in_target"] != "True": continue
    pm = [fix[(u["project"], u["study_id"])]] if (u["project"], u["study_id"]) in fix else res.get(u["study_id"], u["pmids"].split(";"))
    for p in pm:
        if p in rec: proj[u["project"]].add(p); gold[p].append((u["project"], u["study_id"])); comp[(u["project"], u["study_id"])].append(p)
SSS = {}
for pr in proj:
    SSS[pr] = {s["id"]: s for s in json.loads(Path(f"/home/user/neurometabench/data/nimads/{pr}/merged/nimads_studyset.json").read_text())["studies"]}
out = {}
for p in sorted(gold):
    r = rec[p]; d = dict(pmid=p, projects=sorted({g[0] for g in gold[p]}), title=r["title"], journal=r["journal"], year=r["year"], received=r["history"].get("received"),
        authors=[f"{a['fore']} {a['last']}".strip() for a in r["authors"]], affiliation=(r["authors"][0]["aff"] or [""])[0][:220] if r["authors"] else "", grants=(r["grants"] or [])[:8],
        abstract=r["abstract"], neurostore=sorted(ns.get(p, []))[:6], pmcid=r["pmcid"], fulltext=False)
    d["gold"] = [] if d["projects"] == ["dementia"] else [f"{a['name'][:70]} (n={','.join(map(str, (a.get('metadata') or {}).get('sample_sizes') or []))}, {len(a['points'])} foci)" for g in gold[p] if g[0] != "dementia" for a in SSS[g[0]][g[1]]["analyses"]][:8]
    x = ROOT / f"work/xml/{p}.xml"; txt = r["title"] + " " + r["abstract"]
    if x.exists():
        root = etree.parse(str(x), etree.XMLParser(recover=True, huge_tree=True, load_dtd=False, no_network=True)).getroot()
        for e in root.iter(): 
            if isinstance(e.tag, str) and "}" in e.tag: e.tag = e.tag.split("}")[1]
        d["fulltext"] = True; mates = {q for g in d["projects"] for q in proj[g]} - {p}
        doi = {(rec[q]["doi"] or "").lower(): q for q in mates if rec[q]["doi"]}; ttl = {nz(rec[q]["title"])[:60]: q for q in mates}
        rid = {}
        for rf in root.iter("ref"):
            t = tx(rf); n = nz(t); q = None
            for i in rf.iter("pub-id"):
                v = (i.text or "").strip().lower(); q = q or (v if v in mates else None) or doi.get(v)
            q = q or next((ttl[k] for k in ttl if len(k) > 25 and k in n), None)
            if q and rf.get("id"): rid[rf.get("id")] = q
        body = root.find(".//body"); paras = []
        if body is not None:
            for e in list(body.iter("xref")):  # mark citations of review-mates in place
                qs = [rid[z] for z in (e.get("rid") or "").split() if z in rid]
                if qs: e.text = (e.text or "") + "[[" + ",".join(qs) + "]]"
            for sec in body.iter("sec"):
                h = tx(sec.find("title")) if sec.find("title") is not None else ""
                for q in sec.findall("p"): paras.append((h, tx(q)))
            if not paras: paras = [("", tx(q)) for q in body.iter("p")]
        part = [t for h, t in paras if re.search(r"particip|subject|sample|patient|volunteer|recruit|cohort|demograph|clinical", h, re.I)]
        if not part: part = [t for h, t in paras if re.search(r"(right[- ]handed|mean age|years old|gave (written )?(informed )?consent|informed consent)", t, re.I)]
        d["participants"] = " ".join(part)[:1500]
        cue, cit = [], []
        for h, t in paras:
            for s in sents(t):
                if "[[" in s and re.search(r"method|particip|subject|patient|proced|imag|acqui|analys|sample|discuss|result|intro", h + " intro", re.I): cit.append(f"<{h[:40]}> {s[:420]}")
                elif CUE.search(s) and re.search(r"method|particip|subject|patient|proced|task|design|imag|acqui|sample|data|recruit|limit|clinical|paradigm|stimul", h, re.I): cue.append(f"<{h[:40]}> {s[:350]}")
        m = [c for c in cit if re.search(r"method|particip|subject|patient|proced|acqui|sample|recruit|task|design|clinical", c.split(">")[0], re.I) or CUE.search(c)]
        d["cites_mates_methods"] = m[:10]; d["cites_mates_other"] = [c for c in cit if c not in m][:4]; d["reuse_cues"] = cue[:8]
        d["cited_mates"] = sorted(set(rid.values())); txt += " " + " ".join(t for _, t in paras)
        ack = " ".join(tx(e) for e in root.iter("ack")); txt += " " + ack
    else: d["cited_mates"] = sorted(set(r["refs"]) & {q for g in d["projects"] for q in proj[g]} - {p})
    d["datasets"] = sorted({m.group(1) for m in DATA.finditer(txt)})
    out[p] = d
(ROOT / "work/facts.json").write_text(json.dumps(out, indent=0)); (ROOT / "work/proj_pmids.json").write_text(json.dumps({k: sorted(v) for k, v in proj.items()}))
(ROOT / "work/entry_pmids.json").write_text(json.dumps([dict(project=k[0], study_id=k[1], pmids=v) for k, v in comp.items()]))
import statistics as st
print("papers", len(out), "fulltext", sum(d["fulltext"] for d in out.values()), "neurostore facts", sum(bool(d["neurostore"]) for d in out.values()), "with datasets", sum(bool(d["datasets"]) for d in out.values()),
      "median sheet chars", st.median(len(json.dumps(d)) for d in out.values()))
