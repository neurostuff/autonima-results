"""Fetch newest XML version of each PMCID from the PMC open-data bucket into work/xml/<pmcid>.xml.gz (resumable)."""
import json, sys, re, gzip, pathlib, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
B=pathlib.Path(__file__).resolve().parents[1]; X=B/'work/xml'; X.mkdir(parents=True,exist_ok=True)
S='https://pmc-oa-opendata.s3.amazonaws.com/'
def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'python-client'}),timeout=40).read()
        except Exception as e: err=e; time.sleep(1+2*k)
    raise err
def one(p):
    f=X/f'{p}.xml.gz'
    if f.exists(): return 'have'
    try:
        l=get(f'{S}?list-type=2&prefix={p}.').decode()
        v=[int(x) for x in re.findall(rf'<Key>{p}\.(\d+)/{p}\.\d+\.xml</Key>',l)]
        if not v: return 'noxml'
        n=max(v); f.write_bytes(gzip.compress(get(f'{S}{p}.{n}/{p}.{n}.xml'))); return 'ok'
    except Exception as e: return 'err '+str(e)[:60]
from collections import Counter
for k in sys.argv[1:]:
    ids=json.load(open(B/f'work/ids_{k}.json')); t=time.time()
    with ThreadPoolExecutor(12) as ex: r=list(ex.map(one,ids))
    c=Counter(r); print(k,dict(c.most_common(8)),round(time.time()-t),flush=True)
    json.dump({p:s for p,s in zip(ids,r) if s not in('ok','have')},open(B/f'work/fetch_fail_{k}.json','w'))
