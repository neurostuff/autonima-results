"""PubMed records (authors, affiliations, dates, abstract, PMCID) for every PMID in the universe. Cached in work/pubmed."""
import json, re, time, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd
from lxml import etree
ROOT = Path(__file__).resolve().parents[1]; W = ROOT / "work/pubmed"; W.mkdir(parents=True, exist_ok=True)
E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
def get(url, data):
    for k in range(6):
        try:
            time.sleep(1.1)
            r = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(), headers={"User-Agent": "python-urllib"})
            return urllib.request.urlopen(r, timeout=120).read()
        except Exception as e:
            print("retry", k, repr(e)[:120]); time.sleep(5 * (k + 1))
    raise SystemExit("failed")
def tx(e): return "".join(e.itertext()).strip() if e is not None else ""
def parse(art):
    c = art.find("MedlineCitation"); a = c.find("Article")
    au = []
    for x in a.findall("AuthorList/Author"):
        au.append(dict(last=x.findtext("LastName") or x.findtext("CollectiveName") or "", init=x.findtext("Initials") or "", fore=x.findtext("ForeName") or "",
                       aff=[tx(z) for z in x.findall("AffiliationInfo/Affiliation")], orcid=next((tx(z) for z in x.findall("Identifier") if z.get("Source") == "ORCID"), None)))
    pub = a.find("Journal/JournalIssue/PubDate")
    h = {}
    for d in art.findall("PubmedData/History/PubMedPubDate"):
        h[d.get("PubStatus")] = "-".join(f"{int(d.findtext(k)):02d}" for k in ("Year", "Month", "Day") if d.findtext(k))
    ids = {i.get("IdType"): i.text for i in art.findall("PubmedData/ArticleIdList/ArticleId")}
    y = tx(pub) if pub is not None else ""
    refs = [i.text for i in art.findall("PubmedData/ReferenceList//ArticleId") if i.get("IdType") == "pubmed"]
    return dict(pmid=c.findtext("PMID"), title=tx(a.find("ArticleTitle")), journal=a.findtext("Journal/ISOAbbreviation"), year=(re.search(r"\d{4}", y) or [None])[0],
                abstract=" ".join((f"{t.get('Label')}: " if t.get("Label") else "") + tx(t) for t in a.findall("Abstract/AbstractText")),
                authors=au, history=h, pmcid=ids.get("pmc"), doi=ids.get("doi"), refs=refs, mesh=[tx(m) for m in c.findall("MeshHeadingList/MeshHeading/DescriptorName")],
                grants=[g.findtext("GrantID") for g in a.findall("GrantList/Grant") if g.findtext("GrantID")])
q = pd.read_csv(ROOT / "tables/universe_pmids.csv", dtype=str)
have = json.loads((W / "records.json").read_text()) if (W / "records.json").exists() else {}
extra = {x for v in json.loads((ROOT / "tables/resolved_name_only_entries.json").read_text()).values() for x in v} | set(pd.read_csv(ROOT / "tables/gold_pmid_corrections.csv", dtype=str).correct_pmid)  # entries with a name but no PMID
todo = sorted(({p for p in q.pmid if re.fullmatch(r"\d+", p)} | extra) - set(have))
for i in range(0, len(todo), 200):
    f = W / f"batch_{todo[i]}_{len(todo[i:i+200])}.xml"
    if not f.exists(): f.write_bytes(get(E + "efetch.fcgi", dict(db="pubmed", id=",".join(todo[i:i + 200]), retmode="xml")))
    for a in etree.parse(str(f)).getroot().findall("PubmedArticle"):
        r = parse(a); have[r["pmid"]] = r
    print(i, len(have), flush=True)
(W / "records.json").write_text(json.dumps(have))
print("records", len(have), "missing", sorted(set(todo) - set(have)), "with pmcid", sum(bool(r["pmcid"]) for r in have.values()), "with refs", sum(bool(r["refs"]) for r in have.values()))
