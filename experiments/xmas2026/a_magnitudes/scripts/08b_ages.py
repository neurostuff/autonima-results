"""Largest gap between group mean ages, from any table row labelled Age (all papers, automatic; flagged ones are then read by hand). usage: 08b_ages.py <disorder> -> work/ages_<k>.json"""
import sys,json,re,pathlib,statistics
sys.path.insert(0,str(pathlib.Path(__file__).parent)); import jats,pointers
B=jats.B; k=sys.argv[1]; sel=json.load(open(B/f'work/select_{k}.json')); out={}
for p in sel:
    try: T=jats.tables(jats.load(p)) if hasattr(jats,'tables') else []
    except Exception as e: T=[]
    best=[]
    for t in T:
        for r in t['grid']:
            if r and re.match(r'^\W*(mean\s+)?age\b(?!.*(onset|first|diagnos|illness|educat))',r[0],re.I):
                v=[]
                for c in dict.fromkeys(r[1:]):
                    n=pointers.nums(c)
                    if n and 10<n[0]<90 and len(n)>1: v.append(n[0])
                if len(v)>1: best.append((t['tid'],r[:7],round(max(v)-min(v),1)))
    out[p]=best
json.dump(out,open(B/f'work/ages_{k}.json','w')); n=sum(bool(v) for v in out.values()); print(n,'of',len(sel),'papers have a readable age row')
for p,b in out.items():
    if b and b[0][2]>7: print(p,b[0])
