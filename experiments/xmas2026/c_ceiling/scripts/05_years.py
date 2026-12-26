"""Publication year of every expert paper, from PubMed esummary (cached in work/), else the year in its name."""
import csv, json, re, time, urllib.parse, urllib.request
import core as c

ids, names = set(), {}
for p in sorted({p for p, _ in c.targets(True)}):
    ss = c._load(c.NMB / f"data/nimads/{p}/merged/nimads_studyset.json")
    for s in ss["studies"]:
        names[p, str(s["id"])] = s["name"]
        if str(s["id"]).isdigit(): ids.add(str(s["id"]))
cache = c.BET / "work/esummary_years.json"
yr = json.loads(cache.read_text()) if cache.exists() else {}
todo = sorted(ids - set(yr))
for i in range(0, len(todo), 200):
    data = urllib.parse.urlencode({"db": "pubmed", "retmode": "json", "id": ",".join(todo[i:i + 200])}).encode()
    req = urllib.request.Request("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", data=data, headers={"User-Agent": "python-urllib"})
    r = json.loads(urllib.request.urlopen(req, timeout=60).read())["result"]
    for u in r["uids"]:
        m = re.match(r"(\d{4})", r[u].get("epubdate") or r[u].get("pubdate") or "") or re.match(r"(\d{4})", r[u].get("pubdate", ""))
        if m: yr[u] = int(m.group(1))
    cache.write_text(json.dumps(yr)); time.sleep(1.5)
rows, clash = [], 0
for (p, s), n in names.items():
    m = re.findall(r"(?:19|20)\d{2}", n)
    ny = int(m[-1]) if m else None
    y = yr.get(s, ny)
    if s in yr and ny and abs(yr[s] - ny) > 1: clash += 1
    rows.append(dict(project=p, study=s, year=y, source="pubmed" if s in yr else ("name" if ny else "none")))
with open(c.BET / "tables/expert_years.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
import collections
print(len(rows), collections.Counter(r["source"] for r in rows), "pubmed vs name differ by >1 year:", clash)
