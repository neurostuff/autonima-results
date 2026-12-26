"""Supplementary files (docx/xlsx/xls/pdf/csv/doc listing) for structurally relevant papers -> work/supp/<pmcid>/ ."""
import json, sys, re, time, pathlib, importlib
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
sys.path.insert(0,str(pathlib.Path(__file__).parent)); import jats
F=importlib.import_module('02_fetch') if False else None
import urllib.request
B=jats.B; S='https://pmc-oa-opendata.s3.amazonaws.com/'; O=B/'work/supp'; O.mkdir(exist_ok=True)
MRI=re.compile(r'freesurfer|cortical thickness|desikan|FSL.?FIRST|subcortical volume|hippocamp\w+ volume|volBrain|MRI volumetr',re.I)
ABS=re.compile(r'thickness|volum|morphometr|structur|cortical|subcortical|hippocamp|gr[ae]y matter|MRI|imaging',re.I)
CC=re.compile(r'healthy|control|comparison (subjects|participants)|HCs?\b',re.I)
def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'python-client'}),timeout=60).read()
        except Exception as e: err=e; time.sleep(1+2*k)
    raise err
def one(p):
    f=jats.X/f'{p}.xml.gz'; d=O/p
    if not f.exists(): return 'noxml'
    if (d/'_list.json').exists(): return 'have'
    try:
        r=jats.load(p); m=jats.meta(r); b=jats.body(r)
        if m['type'] in('review-article','systematic-review'): return 'review'
        if not(MRI.search(b) and ABS.search(m['title']+' '+m['abstract']) and CC.search(m['abstract']+b[:200000]) and re.search(r'supplement|additional file|appendix|table s\d|etable',b,re.I)): return 'gate'
        l=get(f'{S}?list-type=2&prefix={p}.').decode(); K=re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>',l); v=max(int(re.match(rf'{p}\.(\d+)/',k).group(1)) for k,_ in K)
        got=[]; 
        for k,s in K:
            n=k.split('/')[-1]
            if k.startswith(f'{p}.{v}/') and re.search(r'\.(docx|xlsx|xls|pdf|csv|doc|rtf)$',n,re.I) and not n.startswith(p) and int(s)<25_000_000: got.append((k,int(s)))
        d.mkdir(exist_ok=True)
        for k,s in got: (d/k.split('/')[-1]).write_bytes(get(S+k))
        (d/'_list.json').write_text(json.dumps(got)); return 'ok' if got else 'nosupp'
    except Exception as e: return 'err '+str(e)[:50]
for k in sys.argv[1:]:
    ids=json.load(open(B/f'work/ids_{k}.json')); t=time.time()
    with ThreadPoolExecutor(6) as ex: r=list(ex.map(one,ids))
    print(k,dict(Counter(r).most_common(9)),round(time.time()-t),flush=True)
