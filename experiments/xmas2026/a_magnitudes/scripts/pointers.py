"""Pointer extraction: a reader says WHERE each number is (row/column of a printed table); this code reads the number.
No number in the dataset is ever typed by a model, except group sizes, which must be found verbatim in the article text."""
import re, sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent))
import regions as R
SECT=re.compile(r'^\W*(left|right|bilateral|lh|rh|l|r)\b\.?\s*(hemisphere|hemi|side|brain)?\W*$',re.I)
def nums(cell,comma=False):
    s=str(cell).replace('−','-').replace('–','-').replace('·','.').replace('．','.')
    if comma: s=re.sub(r'(?<=\d),(?=\d)','.',s)
    else:
        s=re.sub(r'(?<=\d),(?=\d{3}(?!\d))','',s)
    s=re.sub(r'\^(?=[a-zA-Z\*#†‡§])',' ',s)
    s=re.sub(r'(\d)\s*[×x\*·]\s*10\s*\^?\s*\(?(-?\s*\d+)\)?',lambda m:f"{m.group(1)}e{m.group(2).replace(' ','')}",s)
    s=re.sub(r'(\d)\s*[Ee]\s*([-+]?)\s*(\d)',r'\1e\2\3',s)
    s=re.sub(r'(?<=[\d\)])\s*-\s*(?=[\d\.])',' ~ ',s) if re.search(r'\d\s*-\s*[\d\.]',re.sub(r'\d+e-\d+','',s)) and 'e-' not in s else s
    return [float(x) for x in re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?',re.sub(r'([-+])\s+(?=[\d\.])',r'\1',s))]
def auto(grid):
    """proposed {row: (region, hemi)} from label cells, a hemisphere column, a preceding hemisphere heading, or a region heading above Left/Right rows"""
    out={}; sec=''; reg=None
    for i,r in enumerate(grid):
        lab=[x for x in r if x]
        if not lab: continue
        hasnum=any(nums(x) for x in r[1:]) and len(set(lab))>1
        if not hasnum:
            m=re.search(r'\b(left|right|lh|rh|bilateral)\b',lab[0],re.I); s,h=R.norm(lab[0])
            if s: reg=s; sec=h or ''
            elif m and len(lab[0])<40: sec={'l':'L','r':'R','b':'B'}[m.group(1)[0].lower()]
            elif i>1: reg=None
            continue
        for c in range(min(4,len(r))):
            s,h=R.norm(r[c])
            if s:
                if not h:
                    for c2 in range(min(4,len(r))):
                        t=r[c2].strip().lower().rstrip('.')
                        if c2!=c and t in('l','left','lh','left hemisphere'): h='L'
                        if c2!=c and t in('r','right','rh','right hemisphere'): h='R'
                        if c2!=c and t in('b','bilateral','both','total','l+r'): h='B'
                out[i]=(s,h or sec); break
        else:
            t=lab[0].strip().lower().rstrip('.:')
            if reg and t in('l','left','lh','left hemisphere','r','right','rh','right hemisphere','total','bilateral','both'): out[i]=(reg,{'l':'L','r':'R'}.get(t[0],'B'))
    return out
def cell(g,rc):
    r,c=rc[:2]
    if r<0 or c<0 or r>=len(g) or c>=len(g[r]): raise IndexError(f'cell r{r}c{c} outside table')
    return g[r][c]
NUM=r'([-+−–]?\s*(?:\d+[\.,·]?\d*|\.\d+)(?:\s*[×x\*·]\s*10\s*\^?\s*\(?[-−–]?\s*\d+\)?|e[-+−]?\d+)?)'
def labelled(t,k,typ=None):
    'compound cells ("F (1,25)=4.63, P=0.041"; "β = -0.07, SE = 0.02, t = -3.28, p = 0.006"): return the part belonging to field k, or None if the cell carries no such label'
    pat={'p':r'\bp(?:[- ]?values?)?\s*[=<>≤⩽⩾≥]\s*','stat':r'(?<![A-Za-z])%s\s*(?:\([^)]*\)|\d+(?:\s*,\s*\d+)?)?\s*=\s*'%({'F':'F','t':'t','z':'z'}.get(typ,'[tFz]')),
         'diff':r'(?:β|\bbeta|\bb|\bB|\bMD|\bdiff(?:erence)?)\s*=\s*','diff_se':r'(?:\bS\.?E\.?M?\.?\s*=\s*|±\s*|\+/[-−]\s*)','d':r"(?:\bd|\bg|Cohen'?s? d)\s*=\s*"}.get(k)
    if not pat: return None
    m=re.search(pat+NUM,t,re.I if k in('p','diff_se') else 0); return m.group(0) if m else None
FIELDS=('pat_mean','pat_sd','ctl_mean','ctl_sd','stat','p','d','diff','diff_se','pct')
def resolve(table,ann):
    """-> (records, errors). ann = one reader JSON object for this table."""
    g=table['grid']; prop=auto(g); recs=[]; err=[]
    for bi,b in enumerate(ann.get('blocks',[])):
        cols=b.get('columns') or {}; rows=b.get('rows','auto')
        if rows=='auto':
            a,z=b.get('row_range') or [0,len(g)-1]
            fix={int(k):v for k,v in (b.get('fix') or {}).items()}
            m={i:prop[i] for i in prop if a<=i<=z}
            for k,v in fix.items():
                if v is None: m.pop(k,None)
                else: m[k]=tuple(v)
            rows=[dict(r=i,region=s,hemi=h) for i,(s,h) in sorted(m.items())]
        for w in rows:
            hemi=w.get('hemi') or b.get('hemi') or ''
            rec=dict(block=bi,patients=b.get('patients'),controls=b.get('controls'),stratum=b.get('stratum'),n_pat=b.get('n_pat'),n_ctl=b.get('n_ctl'),region=w['region'],hemi=hemi,measure=w.get('measure') or b.get('measure'),
                     disp=b.get('disp'),stat_type=b.get('stat_type'),stat_sign=b.get('stat_sign'),d_sign=b.get('d_sign'),pct_sign=b.get('pct_sign'),direction=w.get('direction') or b.get('direction'),df1=b.get('df1',1),r=w.get('r'),texts={})
            cc=w.get('cells') or {k:[w['r'],c] for k,c in cols.items() if c is not None}
            rec['ptr']=cc
            try:
                for k,rc in cc.items():
                    if k not in FIELDS: err.append(f'block {bi}: unknown field {k}'); continue
                    t0=cell(g,rc); rec['texts'][k]=t0
                    if b.get('thousands_point'): t0=re.sub(r'(?<=\d)\.(?=\d{3}(?!\d))','',t0)   # '4.620 ± 510' = 4620 ± 510
                    lb=labelled(t0,k,b.get('stat_type')); t=lb or t0
                    v=nums(re.sub(r'^[^=<>≤⩽⩾≥±]*(?:[=<>≤⩽⩾≥±]|\+/[-−])','',t) if lb else t,ann.get('decimal_comma',False))
                    if len(rc)>2: v=v[rc[2]:]                                    # optional third index: start at the k-th number of a shared cell ('a ± b (L) c ± d (R)')
                    if k in('pat_mean','ctl_mean'):
                        if not v: rec[k]=None; continue
                        rec[k]=v[0]; sk=k[:4]+'sd'
                        if sk not in cc and len(v)>1:
                            if b.get('disp') in('CI95','IQR') and len(v)>2: rec[sk]=[abs(v[1]),abs(v[2])]
                            else: rec[sk]=abs(v[1])
                    elif k in('pat_sd','ctl_sd'):
                        if v: rec[k]=[abs(v[0]),abs(v[1])] if b.get('disp') in('CI95','IQR') and len(v)>1 else abs(v[0])
                    elif k=='p':
                        if v:
                            pi=0
                            rec['p']=abs(v[pi]); rec['p_ineq']='<' if re.search(r'[<≤⩽]',t) else ('>' if '>' in t else '=')
                    elif k in('diff','pct'):
                        if v: rec[k]=v[0]
                    elif k=='diff_se':
                        if v: rec['diff_se']=[v[0],v[1]] if len(v)>1 else abs(v[0])
                    else:
                        # statistic cells such as "F(1, 82) = 5.3" -> number after "="
                        t2=t.split('=')[1] if '=' in t else re.sub(r'^\s*[tFzdUg]\s*\([^)]*\)','',t)
                        v2=nums(t2,ann.get('decimal_comma',False)); v=v2 or v
                        if v: rec[k]=v[0]
                if hemi not in('L','R','B'): rec['hemi']='B'; rec['hemi_note']='not stated'
                recs.append(rec)
            except Exception as e: err.append(f'block {bi} row {w}: {type(e).__name__} {e}')
    return recs,err
def usable(rec):
    f=lambda k:rec.get(k) is not None
    return (f('pat_mean') and f('ctl_mean') and f('pat_sd') and f('ctl_sd')) or f('d') or f('stat') or (f('p') and rec.get('p_ineq')=='=' ) or (f('diff') and f('diff_se'))
def weak(rec):
    'means or % difference without any dispersion: kept, but never used in the primary analysis'
    return (rec.get('pat_mean') is not None and rec.get('ctl_mean') is not None) or rec.get('pct') is not None
