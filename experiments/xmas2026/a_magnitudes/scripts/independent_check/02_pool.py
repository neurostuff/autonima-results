# Blind pooling, own choices:
#  - g = patients-controls; hemi 'B' (or blank) rows count for both hemispheres
#  - several subgroups/time-points/rows for the same region within a paper: n_pat-weighted mean g, variance = mean variance (conservative)
#  - papers of the same cohort (my own site grouping, by the readers' site string only): inverse-variance mean g, variance = min variance (no gain from repeats)
#  - random effects (REML via Paule-Mandel; DL as check); min 3 cohorts per region
#  - PRIMARY = complete+apriori tables; also ALL tables
#  - no exclusion for mixed samples in the primary; |g|>2 rows dropped as implausible (alt: keep)
import pandas as pd,numpy as np,os,sys,json
from scipy import stats
O=os.path.dirname(os.path.abspath(__file__))+'/'; A='/home/user/autonima-results/experiments/xmas2026/a_magnitudes/work/enigma/enigmatoolbox/datasets/summary_statistics/'
COH={'NUSDAST/WashU':'PMC3159796 PMC2996474 PMC4545387 PMC3372633 PMC4781974 PMC6161965 PMC4112520 PMC8968669 PMC9261107 PMC13230089','Huilongguan':'PMC13444367 PMC12512609 PMC8016899 PMC12274616 PMC9619215 PMC9259382','Osaka':'PMC5802568 PMC5775279 PMC7065166','NanjingBrain':'PMC12058731 PMC2855857 PMC9523744 PMC12234461','NKI':'PMC5193361 PMC4681604','EfCiP':'PMC7174331 PMC7502838','OsloTOP':'PMC8379533 PMC7423802 PMC4521864','MCIC':'PMC9420897 PMC3689744','Xiangya':'PMC9135141 PMC4493802','Yangzhou':'PMC10119300 PMC12486847','Jeonju':'PMC6873658 PMC9158464','NIMHANS':'PMC2990822 PMC4008499','Santander':'PMC13650134 PMC6942152','Maryland':'PMC12275942 PMC3298625','Singapore':'PMC3875583 PMC7355174'}
C={p:k for k,v in COH.items() for p in v.split()}
def ref():
    r={}
    for f in('scz_case-controls_CortThick.csv','scz_case-controls_SubVol.csv'):
        x=pd.read_csv(A+f); x.columns=x.columns.str.strip(); dc=[c for c in x if c.startswith('d_')][0]
        for _,q in x.iterrows():
            n=str(q['Structure']).strip()
            if n[1:2]=='_': r[(n[2:].lower(),n[0])]=float(q[dc])
            elif n[1:].lower() in('accumb','amyg','caud','hippo','pal','put','thal'): r[(n[1:].lower(),n[0])]=float(q[dc])
    return pd.Series(r)
def pm(y,v):
    y,v=np.array(y),np.array(v)
    if len(y)==1: return y[0],v[0],0
    def Q(t): w=1/(v+t); m=(w*y).sum()/w.sum(); return (w*(y-m)**2).sum()-(len(y)-1)
    if Q(0)<=0: t=0
    else:
        lo,hi=0,10
        for _ in range(80):
            t=(lo+hi)/2
            if Q(t)>0: lo=t
            else: hi=t
    w=1/(v+t); return (w*y).sum()/w.sum(),1/w.sum(),t
def table(d):
    e=[]
    for h in 'LR': e.append(d[(d.hemi==h)|(~d.hemi.isin(['L','R']))].assign(h=h))
    e=pd.concat(e); e['w']=e.n_pat
    p=e.groupby(['pmcid','region','h']).apply(lambda x:pd.Series(dict(g=np.average(x.g,weights=x.w),v=x.v.mean())),include_groups=False).reset_index()
    p['cohort']=p.pmcid.map(C).fillna(p.pmcid)
    c=p.groupby(['cohort','region','h']).apply(lambda x:pd.Series(dict(g=np.average(x.g,weights=1/x.v),v=x.v.min())),include_groups=False).reset_index()
    return c
def pool(c,kmin=3):
    o=[]
    for (r,h),x in c.groupby(['region','h']):
        if len(x)<kmin: continue
        m,v,t=pm(x.g,x.v); o.append(dict(region=r,h=h,g=m,se=v**.5,tau2=t,k=len(x)))
    o=pd.DataFrame(o); R=ref(); o['enigma']=[R.get((r,h)) for r,h in zip(o.region,o.h)]; o['tissue']=np.where(o.region.isin(['accumb','amyg','caud','hippo','pal','put','thal']),'sub','cort')
    return o
def score(o):
    s={}
    for n,x in(('all',o),('sub',o[o.tissue=='sub']),('cort',o[o.tissue=='cort'])):
        s[n]=(len(x),round(np.corrcoef(x.g,x.enigma)[0,1],3) if len(x)>2 else None,round(stats.spearmanr(x.g,x.enigma)[0],3),round((x.g-x.enigma).abs().mean(),3),round(np.polyfit(x.enigma,x.g,1)[0],2),'k %g-%g med %g'%(x.k.min(),x.k.max(),x.k.median()))
    return s
if __name__=='__main__':
    d=pd.read_csv(O+'my_rows.csv'); d=d[d.g.notna()]
    out=[]
    MIX=['PMC7355174','PMC7174331']
    for name,q in(('PRIMARY complete+apriori, |g|<=2',d[(d.selection!='sigonly')&(d.g.abs()<=2)]),('ALL tables, |g|<=2',d[d.g.abs()<=2]),('complete only',d[(d.selection=='complete')&(d.g.abs()<=2)]),('PRIMARY no |g| cut',d[d.selection!='sigonly']),('ALL no cut',d),('PRIMARY minus mixed-psychosis papers',d[(d.selection!='sigonly')&(d.g.abs()<=2)&~d.pmcid.isin(MIX)]),('ALL minus mixed',d[(d.g.abs()<=2)&~d.pmcid.isin(MIX)])):
        for km in(1,3):
            o=pool(table(q),km); s=score(o); print(name,'kmin',km,'papers',q.pmcid.nunique(),'cohorts',table(q).cohort.nunique()); [print('   ',a,b) for a,b in s.items()]
            out.append(dict(name=name,kmin=km,papers=q.pmcid.nunique(),**{k:str(v) for k,v in s.items()}))
            if name.startswith('PRIMARY complete') and km==3: o.to_csv(O+'blind_pooled.csv',index=False)
    json.dump(out,open(O+'blind_results.json','w'),indent=1)
