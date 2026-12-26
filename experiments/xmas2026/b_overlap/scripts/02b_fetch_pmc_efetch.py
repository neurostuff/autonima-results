"""For PMCIDs missing from the OA bucket, ask PMC efetch; keep only records that come back with a body."""
import json, time, urllib.parse, urllib.request
from pathlib import Path
from lxml import etree
ROOT = Path(__file__).resolve().parents[1]; X = ROOT / "work/xml"
rec = json.loads((ROOT / "work/pubmed/records.json").read_text()); st = json.loads((ROOT / "work/fulltext_status.json").read_text())
todo = [rec[p] for p, s in st.items() if s == "not in OA bucket"]; by = {r["pmcid"].replace("PMC", ""): r["pmid"] for r in todo}
ids = list(by); n = 0
for i in range(0, len(ids), 25):
    time.sleep(1.2)
    d = urllib.parse.urlencode(dict(db="pmc", id=",".join(ids[i:i + 25]), retmode="xml")).encode()
    try: root = etree.fromstring(urllib.request.urlopen(urllib.request.Request("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", data=d, headers={"User-Agent": "python-urllib"}), timeout=180).read(), etree.XMLParser(recover=True, huge_tree=True))
    except Exception as e: print("fail", i, e); continue
    for a in root.findall("article"):
        pid = [x.text.replace("PMC", "") for x in a.findall("front/article-meta/article-id") if (x.get("pub-id-type") or "").startswith("pmc") and x.text]
        pid = next((x for x in pid if x in by), None)
        body = a.find("body")
        if pid and body is not None and len("".join(body.itertext())) > 3000:
            (X / f"{by[pid]}.xml").write_bytes(etree.tostring(a)); st[by[pid]] = "ok (efetch)"; n += 1
print("added", n, "xml", len(list(X.glob("*.xml"))))
(ROOT / "work/fulltext_status.json").write_text(json.dumps(st))
