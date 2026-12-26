"""Open-access full text (JATS XML) from the PMC S3 bucket for every universe paper with a PMCID. Kept in work/ (not redistributed)."""
import json, re, urllib.request, concurrent.futures as cf
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; X = ROOT / "work/xml"; X.mkdir(parents=True, exist_ok=True)
S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
rec = json.loads((ROOT / "work/pubmed/records.json").read_text())
def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=60).read()
        except Exception as e: err = e
    return None
def one(r):
    f = X / f"{r['pmid']}.xml"
    if f.exists(): return r["pmid"], "cached"
    l = get(f"{S3}?list-type=2&prefix={r['pmcid']}.")
    keys = re.findall(r"<Key>([^<]+\.xml)</Key>", (l or b"").decode())
    if not keys: return r["pmid"], "not in OA bucket"
    keys.sort(key=lambda k: int(re.search(r"PMC\d+\.(\d+)/", k).group(1)))
    b = get(S3 + keys[-1])
    if not b: return r["pmid"], "download failed"
    f.write_bytes(b); return r["pmid"], "ok"
todo = [r for r in rec.values() if r.get("pmcid")]
with cf.ThreadPoolExecutor(4) as ex: st = dict(ex.map(one, todo))
(ROOT / "work/fulltext_status.json").write_text(json.dumps(st))
from collections import Counter; print(Counter(st.values()), "xml files", len(list(X.glob("*.xml"))))
