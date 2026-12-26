# Independent extraction: readers' pointers -> numbers -> Hedges g. Own code, no imports from the analysis.
import json,glob,re,math,sys,os
import numpy as np,pandas as pd
from scipy import stats
A='/home/user/autonima-results/experiments/xmas2026/a_magnitudes/'; O=os.path.dirname(os.path.abspath(__file__))+'/'
SUB={'accumb','amyg','caud','hippo','pal','put','thal'}
T={};tags={}
for f in sorted(glob.glob(A+'work/batches/scz_*.json')):
    for t in json.load(open(f))['tables']: T[t['id']]=t
for f in sorted(glob.glob(A+'work/batches/scz_*.txt')):
    cur=None
    for ln in open(f,encoding='utf8'):
        m=re.match(r'=== TABLE (.+?)\s*$',ln)
        if m: cur=m.group(1); tags.setdefault(cur,{}); continue
        m=re.match(r'r(\d+) <(\w+) ([LRB?])>',ln)
        if m and cur: tags[cur][int(m.group(1))]=(m.group(2),m.group(3).replace('?',''))
ann={}
for f in sorted(glob.glob(A+'work/out_primary/scz_*.json')):
    for a in json.load(open(f)): ann[a['id']]=a
NUM=re.compile(r'[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d*\.\d+|\d+)(?:[eE][-+]?\d+)?')
def nums(s,neg=True):
    s=s.replace('−','-').replace('–','-').replace('‐','-').replace('‑','-').replace('\u2009','').replace('·','.').replace('\xa0',' ')
    s=re.sub(r'(?<=\d)\s*-\s*(?=\d)',' to ',s)       # range dash, not minus
    s=re.sub(r'-\s+(?=[\d\.])','-',s)
    s=re.sub(r'(?<=\d) (?=\d{3}(\D|$))','',s)
    s=re.sub(r'(?<=\d)\s*(?:×|x|\*)\s*10\s*\^?\s*(-?\d+)',r'e\1',s)
    out=[]
    for m in NUM.finditer(s):
        try: out.append(float(m.group(0).replace(',','')))
        except: pass
    return out
def cell(g,r,c):
    try: return g[r][c]
    except IndexError: return ''
rows=[];log=[]
for tid,a in ann.items():
    if not a.get('usable'): continue
    if tid not in T: log.append(('no table',tid)); continue
    g=T[tid]['grid']; tg=tags.get(tid,{})
    for bi,b in enumerate(a['blocks']):
        items=[]
        cols=b.get('columns') or {}
        if b['rows']=='auto':
            d=dict(tg); rr=b.get('row_range')
            if rr: d={k:v for k,v in d.items() if rr[0]<=k<=rr[1]}
            for k,v in (b.get('fix') or {}).items():
                k=int(k)
                if v is None: d.pop(k,None)
                else: d[k]=(v[0],v[1] if len(v)>1 else '')
            for k,(reg,h) in sorted(d.items()): items.append(dict(region=reg,hemi=h,r=k,cells={},src='auto'))
        else:
            for r in b['rows']: items.append(dict(region=r['region'],hemi=r.get('hemi'),r=r.get('r'),cells=r.get('cells') or {},direction=r.get('direction'),measure=r.get('measure'),src='list'))
        for it in items:
            reg=it['region']; h=it['hemi'] or b.get('hemi') or ''
            ptr={k:(it['r'],c) for k,c in cols.items()} if it['r'] is not None else {}
            for k,v in it['cells'].items(): ptr[k]=tuple(v[:2]) if v is not None else None
            tx={k:cell(g,*v) for k,v in ptr.items() if v and v[0] is not None}
            V={}
            for k,s in tx.items():
                n=nums(s)
                if not n: continue
                V[k]=n
            rec=dict(id=tid,pmcid=tid.split('|')[0],block=bi,patients=b['patients'],controls=b['controls'],stratum=b.get('stratum'),n_pat=b['n_pat'],n_ctl=b['n_ctl'],region=reg,hemi=h,tissue='sub' if reg in SUB else 'cort',measure=it.get('measure') or b.get('measure'),disp=b.get('disp'),selection=a['selection'],site=a.get('site'),method=a.get('method'),row=it['r'],ptr=json.dumps(ptr),cells=json.dumps(tx,ensure_ascii=False))
            n1,n2=b['n_pat'],b['n_ctl'];N=n1+n2;J=1-3/(4*(N-2)-1);k=math.sqrt(1/n1+1/n2)
            def disp(which):
                key=which+'_sd'
                if key in V: x=V[key]; x=x[0] if len(x)==1 else x
                elif which+'_mean' in V and len(V[which+'_mean'])>1: x=V[which+'_mean'][1:]; x=x[0] if len(x)==1 or b.get('disp') in('SD','SE') else x
                else: return None
                n=n1 if which=='pat' else n2; dsp=b.get('disp')
                if isinstance(x,list):
                    if len(x)<2: return None
                    w=abs(x[1]-x[0]); return w/3.92*math.sqrt(n) if dsp=='CI95' else w/1.349
                return abs(x)*math.sqrt(n) if dsp=='SE' else abs(x)
            mp=V.get('pat_mean',[None])[0]; mc=V.get('ctl_mean',[None])[0]
            sg=None
            if mp is not None and mc is not None and mp!=mc: sg=1 if mp>mc else -1
            sp1,sp2=disp('pat'),disp('ctl')
            if mp is not None and mc is not None and sp1 and sp2 and b.get('disp') not in('none','unknown'):
                sp=math.sqrt(((n1-1)*sp1**2+(n2-1)*sp2**2)/(N-2)); rec['g_means']=J*(mp-mc)/sp; rec['cv']=sp2/abs(mc)
            if sg is None and 'diff' in V: sg=1 if V['diff'][0]>0 else -1
            dr=it.get('direction') or b.get('direction')
            if sg is None and dr: sg={'lower':-1,'higher':1}[dr]
            def sign(x,conv):
                if conv=='pat-ctl': return x
                if conv=='ctl-pat': return -x
                return abs(x)*sg if sg else None
            st=b.get('stat_type')
            if 'stat' in V and st in('t','z','F'):
                x=V['stat'][-1] if len(V['stat'])>1 and re.search(r'=',tx['stat']) else V['stat'][0]
                x=sign(math.sqrt(abs(x)),'unsigned') if st=='F' else sign(x,b.get('stat_sign'))
                if x is not None: rec['g_stat']=J*x*k
            if 'd' in V:
                x=sign(V['d'][0],b.get('d_sign'))
                if x is not None: rec['g_d']=x*J
            mt=re.search(r'\bt\s*=\s*([-−]?[\d\.]+)',tx.get('diff',''))
            if mt: rec['g_diff']=J*float(mt.group(1).replace('−','-'))*k
            elif 'diff' in V and ('diff_se' in V or len(V['diff'])>1):
                se=V['diff_se'] if 'diff_se' in V else V['diff'][1:]
                if tx.get('diff_se')==tx.get('diff') and len(V['diff'])>1: se=V['diff'][1:]
                se=se[0] if len(se)==1 else abs(se[1]-se[0])/3.92
                if se: rec['g_diff']=J*V['diff'][0]/se*k
            if 'p' in V and '<' not in tx['p'] and '>' not in tx['p'] and 0<V['p'][0]<1 and sg:
                rec['g_p']=J*sg*stats.t.isf(V['p'][0]/2,N-2)*k
            for q in('g_means','g_stat','g_d','g_diff','g_p'):
                if rec.get(q) is not None: rec['g']=rec[q]; rec['route']=q[2:]; break
            rec['mp'],rec['mc']=mp,mc
            if rec.get('g') is not None: rec['v']=N/(n1*n2)+rec['g']**2/(2*N)
            rows.append(rec)
d=pd.DataFrame(rows); d.to_csv(O+'my_rows.csv',index=False)
print(len(d),'rows',d.g.notna().sum(),'with g',d.pmcid.nunique(),'papers'); print(d.route.value_counts().to_dict()); print(log)
print(d.measure.value_counts(dropna=False).to_dict(), d.hemi.value_counts(dropna=False).to_dict())
bad=d[d.g.isna()]; print(bad.groupby('id').size())
print(d[d.g.abs()>1.5][['id','patients','region','hemi','g','route','disp','cells']].to_string())
