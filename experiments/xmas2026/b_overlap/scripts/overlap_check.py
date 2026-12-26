#!/usr/bin/env python3
"""overlap_check.py -- first-pass screen for papers that may share participants. No LLM.

    python overlap_check.py PMID PMID PMID ...                PMIDs on the command line
    python overlap_check.py --pmids list.txt                 or one per line in a file
    python overlap_check.py --studyset nimads_studyset.json  PMIDs, sample sizes and coordinates from a NiMADS studyset
        [--fulltext]   also read open-access full text (PMC, S3) for sentences where one paper cites the other as its sample
        [--level high|medium|low]  what to print (default medium)   [--csv out.csv]   [--cache DIR]

It looks at PubMed author lists (rare names and first/last position count more), affiliations, dates, sample sizes written in the
abstract or stored in the studyset, shared named datasets, near-identical coordinate lists (also across a Talairach/MNI change),
and, with --fulltext, reuse wording next to a citation of the other paper. It prints suspects with reasons.

A flag is a reason to read two methods sections. It is not a finding: most labs run many samples. Needs only the standard
library and numpy. PubMed is asked at most once a second, 200 records at a time; answers are cached.
"""
from __future__ import annotations
import argparse, csv, itertools, json, math, re, sys, time, unicodedata, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
import numpy as np

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"; S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
DATASETS = re.compile(r"\b(ADNI|Alzheimer'?s Disease Neuroimaging Initiative|Human Connectome Project|HCP|ABIDE|ADHD-200|IMAGEN|ABCD Study|UK Biobank|PPMI|FTLDNI|NIFD|NACC|OASIS|COBRE|1000 Functional Connectomes|ENIGMA|OpenfMRI|OpenNeuro|NKI[- ]Rockland|GENFI|Philadelphia Neurodevelopmental Cohort|CamCAN|Cam-CAN|FRONTIER)\b")
REUSE = re.compile(r"same (participants|subjects|sample|patients|individuals|volunteers|cohort|data|group)|subset of|sub-?sample|overlap|(part|portion) of (a|an|the|our)|larger (study|trial|sample|cohort|project)|re-?analy[sz]|(previously|already|elsewhere|earlier).{0,40}(reported|published|described)|(reported|published|described) (previously|elsewhere|in)|also (participated|took part|included)|drawn from|included in (a|the|our) (previous|earlier)", re.I)
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
WORDS |= {t: v for t, v in zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10))}
WORDS |= {f"{t} {u}": a + b for t, a in list(WORDS.items()) if a >= 20 and a % 10 == 0 for u, b in list(WORDS.items()) if 0 < b < 10}
NUM = "|".join(sorted(WORDS, key=len, reverse=True))
PEOPLE = r"(?:subjects|participants|volunteers|patients|controls|individuals|adults|women|men|males|females|students|smokers|drinkers|users|adolescents|children|people|persons|healthy|right.handed|boys|girls|veterans|abusers|gamblers)"
STOP = set("department university institute school medical medicine center centre national psychiatry psychology neuroscience hospital research college usa the and for brain cognitive imaging sciences science division laboratory health clinical faculty neurology electronic address radiology human mental behavioral program group unit china germany states united kingdom california york".split())

REFS = {}
def fold(s): return re.sub(r"[^a-z ]", "", unicodedata.normalize("NFKD", (s or "").replace("ø", "o").replace("ß", "ss").replace("ł", "l")).encode("ascii", "ignore").decode().lower().replace("-", " ")).strip()
def text(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip() if e is not None else ""
def http(url, data=None, tries=5):
    for k in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url, data=urllib.parse.urlencode(data).encode() if data else None, headers={"User-Agent": "python-urllib"}), timeout=120).read()
        except Exception as e: err = e; time.sleep(3 * (k + 1))
    raise SystemExit(f"could not fetch {url.split('?')[0]}: {err}")

def pubmed(pmids, cache):
    cache.mkdir(parents=True, exist_ok=True); f = cache / "overlap_check_pubmed.json"; have = json.loads(f.read_text()) if f.exists() else {}
    todo = [p for p in pmids if p not in have]
    for i in range(0, len(todo), 200):
        if i: time.sleep(1.1)
        for a in ET.fromstring(http(EUTILS, dict(db="pubmed", id=",".join(todo[i:i + 200]), retmode="xml"))).findall("PubmedArticle"):
            c = a.find("MedlineCitation"); r = c.find("Article"); d = re.search(r"\d{4}", text(r.find("Journal/JournalIssue/PubDate")))
            have[c.findtext("PMID")] = dict(title=text(r.find("ArticleTitle")), abstract=text(r.find("Abstract")), year=int(d.group()) if d else None, doi=next((x.text for x in a.findall("PubmedData/ArticleIdList/ArticleId") if x.get("IdType") == "doi"), None),
                pmcid=next((x.text for x in a.findall("PubmedData/ArticleIdList/ArticleId") if x.get("IdType") == "pmc"), None),
                authors=[dict(last=x.findtext("LastName") or x.findtext("CollectiveName") or "", fore=x.findtext("ForeName") or "", aff=[text(z) for z in x.findall("AffiliationInfo/Affiliation")]) for x in r.findall("AuthorList/Author")])
    f.write_text(json.dumps(have)); return have

def sample_sizes(t):
    out = set(); t = re.sub(r"(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[-\u2010\u2011 ](one|two|three|four|five|six|seven|eight|nine)\b", r"\1 \2", t, flags=re.I)
    for m in re.finditer(rf"\b(\d{{1,4}}|{NUM})\b(?=(?:[\s-]+[a-z-]+){{0,4}}[\s-]+{PEOPLE}\b)", t.lower()):
        v = int(m.group(1)) if m.group(1).isdigit() else WORDS[m.group(1)]
        if 5 <= v <= 5000: out.add(v)
    for m in re.finditer(r"\bn\s*=\s*(\d{1,4})\b", t, re.I):
        if int(m.group(1)) >= 5: out.add(int(m.group(1)))
    return out

def same_person(a, b):
    if fold(a["last"]) != fold(b["last"]) or not fold(a["last"]): return False
    x, y = fold(a["fore"]), fold(b["fore"])
    if not x or not y: return True
    p, q = x.split()[0], y.split()[0]
    return (p.startswith(q) or q.startswith(p) or x.replace(" ", "") == y.replace(" ", "")) if len(p) > 1 and len(q) > 1 else p[0] == q[0]

def tal2mni(x):  # Lancaster et al. 2007 (icbm_other), as in NiMARE
    M = np.array([[0.9357, 0.0029, -0.0072, -1.0423], [-0.0065, 0.9396, -0.0726, -1.3940], [0.0103, 0.0752, 0.8967, 3.6475], [0, 0, 0, 1]]); return (np.c_[x, np.ones(len(x))] @ np.linalg.inv(M).T)[:, :3]

def studyset_info(path):
    """PMID -> sample sizes and coordinate lists. A study id that bundles several PMIDs gives each of them the same data."""
    ns, xyz = defaultdict(set), defaultdict(list)
    for s in json.loads(Path(path).read_text())["studies"]:
        for p in re.findall(r"\b\d{5,9}\b", str((s.get("metadata") or {}).get("pmids") or s["id"])):
            ns[p]
            for a in s["analyses"]:
                ns[p] |= {int(v) for v in ((a.get("metadata") or {}).get("sample_sizes") or []) if v}
                P = [q for q in a["points"] if len(q.get("coordinates") or []) == 3]
                if len(P) >= 3:
                    x = np.array([q["coordinates"] for q in P], float); t = np.array([str(q.get("space") or "MNI").upper().startswith("TAL") for q in P]); m = x.copy()
                    if t.any(): m[t] = tal2mni(x[t])
                    xyz[p].append((a.get("name") or "", x, m, tal2mni(x)))
    return ns, xyz

def copied(A, B, tol=1.5):
    """Best near-identical list between two papers: (share of the shorter list, foci matched, description)."""
    best = (0, 0, "")
    if not A or not B: return best
    SA, SB = [[np.vstack([a[i] for a in Z]) for i in (1, 2, 3)] for Z in (A, B)]  # quick look at all foci pooled, before comparing list by list
    if max(int((np.abs(SA[i][:, None] - SB[j][None]).max(2) <= tol).any(1).sum()) for i, j in ((0, 0), (1, 1), (2, 0), (0, 2))) < 3: return best
    for a in A:
        for b in B:
            for i, j in ((1, 1), (2, 2), (3, 1), (1, 3)):
                h = (np.abs(a[i][:, None] - b[j][None]).max(2) <= tol); k = int(min(h.any(0).sum(), h.any(1).sum())); s = k / min(len(a[1]), len(b[1]))
                if k >= 3 and s > best[0]: best = (s, k, f"{k} of {min(len(a[1]), len(b[1]))} foci identical ('{a[0][:40]}' / '{b[0][:40]}')")
    return best

def fulltext(rec, p, cache):
    f = cache / f"{p}.xml"
    if not f.exists():
        if not rec.get("pmcid"): return None
        ks = re.findall(r"<Key>([^<]+\.xml)</Key>", http(f"{S3}?list-type=2&prefix={rec['pmcid']}.").decode())
        if not ks: return None
        f.write_bytes(http(S3 + sorted(ks)[-1]))
    try: return ET.parse(f).getroot()
    except ET.ParseError: return None

def cites_as_sample(root, other):
    """Sentences in the methods-like sections that cite `other` and use reuse wording."""
    if id(root) not in REFS: REFS[id(root)] = [(r.get("id"), t := text(r).lower(), re.sub(r"[^a-z]", "", t)) for r in root.iter("ref")]
    key = re.sub(r"[^a-z]", "", other["title"].lower())[:60]; rid = {i for i, t, z in REFS[id(root)] if (len(key) > 25 and key in z) or (other.get("doi") and other["doi"].lower() in t)}
    if not rid: return []
    out = []
    for sec in root.iter("sec"):
        if not re.search(r"method|particip|subject|patient|sample|procedure|design|recruit|material", text(sec.find("title")), re.I): continue
        for p in sec.iter("p"):
            t = "".join((x.text or "") for x in [p]); 
            for x in p: t += (" @@CITE@@ " if x.tag == "xref" and x.get("rid") in rid else text(x)) + (x.tail or "")
            out += [s.replace("@@CITE@@", "[that paper]").strip()[:200] for s in re.split(r"(?<=[a-z)\]][.!?])\s+(?=[A-Z])", re.sub(r"\s+", " ", t)) if "@@CITE@@" in s and REUSE.search(s)]
    return out

def check(pmids, ns=None, xyz=None, use_fulltext=False, cache=Path(".overlap_cache"), records=None):
    """Score every pair. Returns a list of dicts sorted by score; level is high (>=6), medium (>=4) or low."""
    ns, xyz = ns or {}, xyz or {}; R = records or pubmed(pmids, cache); P = [p for p in dict.fromkeys(pmids) if p in R]; fores = defaultdict(set)
    for p in P:
        for a in R[p]["authors"]: fores[fold(a["last"])].add(fold(a["fore"])[:3])
    common = {l for l, f in fores.items() if len(f) >= 4} | {"wang", "zhang", "li", "liu", "chen", "yang", "huang", "zhao", "wu", "zhou", "xu", "sun", "zhu", "lin", "lee", "kim", "park", "smith", "wei", "he", "hu", "ma", "guo", "gao", "luo"}
    aff = {p: {w for a in R[p]["authors"] for x in a["aff"] for w in re.findall(r"[a-z]{4,}", fold(x))} - STOP for p in P}; N = {p: set(ns.get(p, ())) | sample_sizes(R[p]["abstract"]) for p in P}
    D = {p: {m.group(1) for m in DATASETS.finditer(R[p]["title"] + " " + R[p]["abstract"])} for p in P}; roots = {p: fulltext(R[p], p, cache) for p in P} if use_fulltext else {}; out = []
    for p, q in itertools.combinations(P, 2):
        A, C = R[p]["authors"], R[q]["authors"]; why, s = [], 0.0; sh = {}
        for i, a in enumerate(A):
            for j, b in enumerate(C):
                if same_person(a, b): sh[fold(a["last"])] = max(sh.get(fold(a["last"]), 0), (1 if fold(a["last"]) not in common else .3) * (1.5 if i in (0, len(A) - 1) and j in (0, len(C) - 1) else 1))
        if sh:
            frac = len(sh) / max(1, min(len(A), len(C))); s += min(3.0, sum(sh.values()) * .75) + (1 if frac >= .75 and len(sh) >= 2 else 0); why.append(f"{len(sh)} shared author{'s' * (len(sh) > 1)} ({', '.join(sorted(sh))[:60]})")
            gap = abs((R[p]["year"] or 0) - (R[q]["year"] or 0))
            if gap <= 2: s += 1; why.append(f"{gap} y apart")
            elif gap > 5: s -= 1.5
            c = {x for x in N[p] & N[q]}
            if c: s += 1.5; why.append("same n " + ",".join(map(str, sorted(c)[:3])))
            if aff[p] and aff[q] and len(aff[p] & aff[q]) / min(len(aff[p]), len(aff[q])) >= .5: s += .5; why.append("same institution")
        if D[p] & D[q]: s += 4; why.append("same named dataset " + ",".join(D[p] & D[q]))
        z = copied(xyz.get(p, ()), xyz.get(q, ()))
        if z[0] >= .25: s += 8 if z[0] >= .7 else 3; why.append(z[2])
        if use_fulltext and (sh or s):
            for x, y in ((p, q), (q, p)):
                if roots.get(x) is not None:
                    c = cites_as_sample(roots[x], R[y])
                    if c: s += 2; why.append(f"{x} methods: \"{c[0][:110]}\"")
        if s > 0: out.append(dict(a=p, b=q, score=round(s, 2), level="high" if s >= 6 else "medium" if s >= 4 else "low", reasons="; ".join(why)))
    return sorted(out, key=lambda r: -r["score"])

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("pmid", nargs="*"); ap.add_argument("--pmids"); ap.add_argument("--studyset"); ap.add_argument("--fulltext", action="store_true")
    ap.add_argument("--level", choices=("high", "medium", "low"), default="medium"); ap.add_argument("--csv"); ap.add_argument("--cache", type=Path, default=Path(".overlap_cache")); a = ap.parse_args()
    ids = list(a.pmid) + (re.findall(r"\b\d{5,9}\b", Path(a.pmids).read_text()) if a.pmids else []); ns = xyz = None
    if a.studyset: ns, xyz = studyset_info(a.studyset); ids += list(ns)
    if len(set(ids)) < 2: ap.error("give at least two PMIDs")
    r = check(ids, ns, xyz, a.fulltext, a.cache); keep = {"high": ("high",), "medium": ("high", "medium"), "low": ("high", "medium", "low")}[a.level]; r = [x for x in r if x["level"] in keep]
    for x in r: print(f"{x['level']:6s} {x['score']:5.1f}  {x['a']} + {x['b']}  {x['reasons']}")
    print(f"{len(r)} suspected pairs among {len(set(ids))} papers", file=sys.stderr)
    if a.csv and r:
        with open(a.csv, "w", newline="") as fh: w = csv.DictWriter(fh, r[0].keys()); w.writeheader(); w.writerows(r)

if __name__ == "__main__": main()
