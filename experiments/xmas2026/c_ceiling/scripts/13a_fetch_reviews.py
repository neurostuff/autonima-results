"""Download the article XML of open-access meta-analyses (PMC open-access bucket) into work/reviews and list their tables.
Usage: 13a_fetch_reviews.py PMC... ; the ones used here: PMC10403290 PMC10868133 PMC12290865 PMC4499672 PMC5153561 PMC5686258 PMC6136767 PMC6302237 PMC6581736 PMC7933165 PMC8111920 PMC9616258"""
import sys,re,urllib.request,urllib.parse
from pathlib import Path
from lxml import etree
B="https://pmc-oa-opendata.s3.amazonaws.com/"
for a in sys.argv[1:]:
    p=Path(__file__).resolve().parents[1]/"work/reviews"/(a+".xml"); p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        l=urllib.request.urlopen(B+"?list-type=2&prefix="+a+".",timeout=60).read().decode(); k=[x for x in re.findall(r"<Key>([^<]+)</Key>",l) if x.endswith(".xml")]
        if not k: print(a,"none"); continue
        k.sort(key=lambda x:int(re.search(r"\.(\d+)/",x).group(1))); p.write_bytes(urllib.request.urlopen(B+k[-1],timeout=60).read())
    t=etree.parse(str(p),etree.XMLParser(recover=True,resolve_entities=False,no_network=True)); print("==",a," ".join(t.find(".//article-title").itertext())[:110])
    for w in t.iter("table-wrap"):
        rows=w.findall(".//tr"); cap=" ".join(" ".join(w.find("caption").itertext()).split())[:110] if w.find("caption") is not None else ""
        r1=[" ".join(" ".join(c.itertext()).split())[:25] for r in rows[2:3] for c in r]
        print("  ",w.get("id"),len(rows),cap,"|",r1[:6])
