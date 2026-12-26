"""Turn selected tables into compact reader batches: work/batches/<name>.txt (for the reader) + .json (for the validator).
usage: 04_batches.py <disorder> [max_chars_per_batch]"""
import json, sys, re, pathlib, random
sys.path.insert(0,str(pathlib.Path(__file__).parent)); import jats, pointers, supp, importlib
regcount=importlib.import_module('03_prefilter').regcount
B=jats.B; O=B/'work/batches'; T=O/'text'; T.mkdir(parents=True,exist_ok=True)
def hints(body,abstract):
    S=re.split(r'(?<=[\.\?!])\s+(?=[A-Z])',body); out=[]
    for s in S:
        if len(s)<450 and re.search(r'\d',s) and re.search(r'patient|participants|control|subjects|recruit',s,re.I) and re.search(r'\bn\s*=\s*\d|\b\d{2,4}\b.{0,60}(patient|control|healthy|schizo|participants|subjects|individuals)',s,re.I): out.append(s)
        if len(out)>=6: break
    d=[s for s in S if len(s)<350 and re.search(r'dataset|database|consortium|COBRE|recruited (from|at|through)|hospital',s,re.I)][:2]
    return out,d
def render(m,t,g):
    P=pointers.auto(g); L=[]
    L.append(f"=== TABLE {m['pmcid']}|{t['tid']}")
    L.append(f"label: {t['label']}  caption: {t['caption'][:700]}")
    if t['foot']: L.append(f"footnotes: {t['foot'][:900]}")
    L.append(f"size: {len(g)} rows x {len(g[0])} columns (rows r0.., columns c0..)")
    for i,r in enumerate(g):
        tag=f" <{P[i][0]} {P[i][1] or '?'}>" if i in P else ''
        L.append(f"r{i}{tag} "+' '.join(f'c{j}={x[:70]}' for j,x in enumerate(r) if x!='' and not(j>0 and x==r[j-1] and len(x)>12)))
    return '\n'.join(L)
ENIG=re.compile(r'ENIGMA|Enhancing Neuro ?Imaging Genetics|van Erp|Laansma|Hibar|Schmaal',re.I)
def redact(t):
    'readers must not meet the target: drop every sentence naming the consortium or its lead authors (added after the schizophrenia batches went out)'
    return ' '.join('[sentence removed]' if ENIG.search(x) else x for x in re.split(r'(?<=[\.\?!])\s+(?=[A-Z\[(])',t))
def main(k,cap=60000,tag=''):
    sel=json.load(open(B/f'work/select_{k}.json')); C={m['pmcid']:m for m in json.load(open(B/f'work/cand_{k}.json'))}
    items=[]
    for p,tids in sel.items():
        m=C[p]; r=jats.load(p); body=jats.body(r)
        if k!='scz': body=redact(body); m['abstract']=redact(m['abstract'])
        (T/f'{p}.txt').write_text(m['title']+'\n\nABSTRACT: '+m['abstract']+'\n\n'+body)
        h,d=hints(body,m['abstract']); tt=[t for t in m['tables'] if t['tid'] in tids]
        for t in tt:
            q=re.search(r'^(.*\.pdf)#p(\d+)$',t['tid'],re.I)
            if q:
                try: G=supp.pdf_ruled(B/'work/supp'/p/q.group(1),int(q.group(2)),regcount)
                except Exception: G=[]
                if G: t['grid']=max(G,key=len); t['caption']=t['caption'].replace('text-split','ruled table')
                else: t['caption']+=' [columns were split on white space: check alignment row by row]'
            t['grid']=t['grid'][:260]
        s=f"\n\n######## PAPER {p} ({m['year']}) {m['title']}\nabstract: {m['abstract'][:1300]}\nsentences about samples: "+' || '.join(h)+"\nrecruitment/dataset: "+' || '.join(d)+'\n'+'\n'.join(render(m,t,t['grid']) for t in tt)
        items.append((p,s,[dict(id=f"{p}|{t['tid']}",pmcid=p,tid=t['tid'],caption=t['caption'],foot=t['foot'],grid=t['grid']) for t in tt]))
    random.Random(1).shuffle(items)
    bat=[]; cur=[]; n=0; nt=0
    for it in items:
        if cur and (n+len(it[1])>cap or nt+len(it[2])>24): bat.append(cur); cur=[]; n=nt=0
        cur.append(it); n+=len(it[1]); nt+=len(it[2])
    if cur: bat.append(cur)
    for i,b in enumerate(bat):
        nm=f'{k}{tag}_{i+1:02d}'; (O/f'{nm}.txt').write_text(''.join(x[1] for x in b).strip()+'\n'); json.dump(dict(batch=nm,disorder=k,tables=[t for x in b for t in x[2]]),open(O/f'{nm}.json','w'))
        print(nm,len(b),'papers',sum(len(x[2]) for x in b),'tables',sum(len(x[1]) for x in b),'chars')
if __name__=='__main__': main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 60000)
