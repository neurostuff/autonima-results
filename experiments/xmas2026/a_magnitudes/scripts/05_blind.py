"""Random ~15% of tables re-batched for an independent second reading. usage: 05_blind.py <disorder> <n_tables> <n_batches>"""
import json, sys, re, random, pathlib, shutil
B=pathlib.Path(__file__).resolve().parents[1]; O=B/'work/batches'; Q=B/'work/blind'; (Q/'text').mkdir(parents=True,exist_ok=True)
k,n,nb=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); T={}; P={}
for f in sorted(O.glob(f'{k}_[0-9][0-9].json')):
    for t in json.load(open(f))['tables']: T[t['id']]=t
    for s in re.split(r'(?=^######## PAPER )',f.with_suffix('.txt').read_text(),flags=re.M):
        if s.strip():
            h,*tb=re.split(r'(?=^=== TABLE )',s,flags=re.M)
            for x in tb: P[re.match(r'=== TABLE (.+)',x).group(1).strip()]=(h,x)
ids=sorted(T); random.Random(20261225).shuffle(ids); ids=ids[:n]
for i in range(nb):
    b=ids[i::nb]; nm=f'recheck_{k}_{i+1}'
    (Q/f'{nm}.txt').write_text('\n'.join(P[x][0]+P[x][1] for x in b)); json.dump(dict(batch=nm,disorder=k,tables=[T[x] for x in b]),open(Q/f'{nm}.json','w'))
    for x in b: shutil.copy(O/'text'/f"{x.split('|')[0]}.txt",Q/'text')
    print(nm,len(b),'tables',(Q/f'{nm}.txt').stat().st_size,'bytes')
