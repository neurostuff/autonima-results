"""Reader pointers -> numbers -> Hedges g (patients minus controls) per row. Writes tables/effects_<k>.csv and extraction QC."""
import json, sys, math, re, pathlib, glob
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0,str(pathlib.Path(__file__).parent)); import pointers, regions as R
B=pathlib.Path(__file__).resolve().parents[1]
def sdof(v,disp,n):
    if v is None: return None
    if isinstance(v,(list,tuple)):
        w=abs(v[1]-v[0]); return w/3.92*math.sqrt(n) if disp=='CI95' else w/1.349
    if disp=='SE': return v*math.sqrt(n)
    return v
def effects(r):
    n1,n2=r['n_pat'],r['n_ctl']; N=n1+n2; J=1-3/(4*(N-2)-1); k=math.sqrt(1/n1+1/n2); o={}
    mp,mc=r.get('pat_mean'),r.get('ctl_mean'); sgn=None
    if mp is not None and mc is not None:
        if mp!=mc: sgn=1 if mp>mc else -1
        s1,s2=sdof(r.get('pat_sd'),r['disp'],n1),sdof(r.get('ctl_sd'),r['disp'],n2)
        if s1 and s2:
            sp=math.sqrt(((n1-1)*s1**2+(n2-1)*s2**2)/(N-2)); o['g_means']=J*(mp-mc)/sp; o['cv_ctl']=s2/abs(mc) if mc else None
    if r.get('diff') is not None and sgn is None: sgn=1 if r['diff']>0 else -1
    dirn={'lower':-1,'higher':1}.get(r.get('direction')) 
    def sign(v,conv):
        if conv=='pat-ctl': return v
        if conv=='ctl-pat': return -v
        s=sgn or dirn
        return abs(v)*s if s else None
    if r.get('d') is not None:
        x=sign(r['d'],r.get('d_sign')); 
        if x is not None: o['g_d']=x
    if r.get('stat') is not None and r.get('stat_type') in('t','F','z') and (r.get('df1') or 1)==1:
        v=r['stat']
        if r['stat_type']=='F': v=math.sqrt(abs(v)); c='unsigned'
        else: c=r.get('stat_sign')
        x=sign(v,c)
        if x is not None: o['g_stat']=J*x*k
    if r.get('diff') is not None and r.get('diff_se'):
        se=r['diff_se']; se=abs(se[1]-se[0])/3.92 if isinstance(se,(list,tuple)) else se
        if se: o['g_diff']=J*r['diff']/se*k
    if r.get('p') is not None and r.get('p_ineq')=='=' and 0<r['p']<1:
        x=sign(stats.t.isf(max(r['p'],1e-15)/2,N-2),'unsigned')
        if x is not None: o['g_p']=J*x*k
    for q in('g_means','g_d','g_stat','g_diff','g_p'):
        if o.get(q) is not None: o['g']=o[q]; o['route']=q[2:]; break
    if 'g' in o:
        # where does the SIGN come from? 'means' = both group means are printed and code compared them; 'label' = a reader's stat_sign / d_sign / direction / orientation of a printed difference
        q=o['route']; lab={'d':r.get('d_sign'),'stat':r.get('stat_sign') if r.get('stat_type')!='F' else 'unsigned'}.get(q)
        o['sign_source']='means' if q=='means' or (q in('d','stat','p') and lab not in('pat-ctl','ctl-pat') and mp is not None and mc is not None and mp!=mc) else 'label'
    if 'g' in o: o['v']=N/(n1*n2)+o['g']**2/(2*N)
    return o
CTL=re.compile(r'\b(controls?|hc|hcs|nc|ncs|cn|healthy|ctrls?|ctl|con|normal|comparison|hv|hvs|non-?pd|unaffected|volunteers?|cs)\b',re.I)
def header_check(g,ptr):
    'does the cell heading over the control mean name controls, and the one over the patient mean not? (True / False / None = heading does not say)'
    def head(rc):
        r,c=rc[:2]; return ' '.join(dict.fromkeys(x[c] for x in g[:max(1,min(r,6))] if c<len(x) and not re.fullmatch(r'[-\d\.\s±()]*',x[c]))),' '.join(g[r][:c])
    if 'pat_mean' not in ptr or 'ctl_mean' not in ptr: return None
    (hp,lp),(hc,lc)=head(ptr['pat_mean']),head(ptr['ctl_mean'])
    if ptr['pat_mean'][1]==ptr['ctl_mean'][1]: hp,hc=lp,lc     # groups are in rows
    a,b=bool(CTL.search(hp)),bool(CTL.search(hc))
    return True if b and not a else (False if a and not b else None)
def build(k,folder):
    T={}; rows=[]; meta=[]
    for f in sorted((B/'work/batches').glob(f'{k}_[0-9][0-9].json')):
        for t in json.load(open(f))['tables']: T[t['id']]=t
    ANN={}; EXC=json.load(open(B/'scripts/exclusions.json'))
    for f in sorted((B/'work'/folder).glob(f'*{k}_*.json')):      # files numbered 90 (scripts/06b_recover.py) come last and replace earlier entries for the same table
        for a in json.load(open(f)): ANN[a['id']]=(f,a)
    if 1:
        for f,a in ANN.values():
            if a['id'].split('|')[0] in EXC and a.get('usable'): a=dict(a,usable=False,reason='EXCLUDED BY RULE: '+EXC[a['id'].split('|')[0]])
            meta.append(dict(id=a['id'],usable=a.get('usable'),reason=a.get('reason'),selection=a.get('selection'),evidence=a.get('selection_evidence'),method=a.get('method'),covariates=a.get('covariates'),site=a.get('site'),note=a.get('note'),batch=f.stem))
            if not a.get('usable') or a['id'] not in T: continue
            recs,err=pointers.resolve(T[a['id']],a)
            for e in err: print('ERR',a['id'],e)
            for r in recs:
                o=effects(r); tx=r.pop('texts'); o['header_ok']=header_check(T[a['id']]['grid'],r.pop('ptr'))
                rows.append(dict(id=a['id'],pmcid=a['id'].split('|')[0],disorder=k,selection=a['selection'],method=a.get('method'),covariates=a.get('covariates'),site=a.get('site'),tissue=R.tissue(r['region']),**{q:v for q,v in r.items()},cells=json.dumps(tx,ensure_ascii=False),**o))
    return pd.DataFrame(rows),pd.DataFrame(meta)
if __name__=='__main__':
    k=sys.argv[1]; folder=sys.argv[2] if len(sys.argv)>2 else 'out_primary'; tag='' if folder=='out_primary' else '_second'
    d,m=build(k,folder); d.to_csv(B/f'tables/effects_{k}{tag}.csv',index=False); m.to_csv(B/f'tables/table_decisions_{k}{tag}.csv',index=False)
    print(len(m),'tables read;',int(m.usable.sum()),'usable;',d.pmcid.nunique(),'papers;',len(d),'rows;',int(d.g.notna().sum()),'with g'); print(d.route.value_counts().to_dict())
