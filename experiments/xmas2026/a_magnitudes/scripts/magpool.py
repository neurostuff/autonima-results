"""Shared functions: cohort de-duplication, DerSimonian-Laird pooling, cohort bootstrap, label and spin nulls, comparison with ENIGMA profiles."""
import pathlib, numpy as np, pandas as pd
B=pathlib.Path(__file__).resolve().parents[1]
def expand(e):
    'a both-hemispheres value counts for L and R'
    b=e[e.hemi=='B']; return pd.concat([e[e.hemi!='B'],b.assign(hemi='L',both=1),b.assign(hemi='R',both=1)],ignore_index=True)
def dedupe(x):
    'within region x hemisphere keep the largest n among papers sharing any cohort tag'
    keep=[]
    for _,h in x.assign(N=x.n_pat+x.n_ctl).sort_values(['N','pmcid'],ascending=[False,True]).groupby(['region','hemi']):
        used=set()
        for r in h.itertuples():
            t=set(r.tags.split(';'))
            if not t&used: keep.append(r.Index); used|=t
    return x.loc[sorted(keep)].copy()
def groups(x):
    'connected groups of papers sharing tags -> integer id'
    par={}
    def f(a):
        while par.setdefault(a,a)!=a: a=par[a]
        return a
    for p,t in x[['pmcid','tags']].drop_duplicates().itertuples(index=False):
        for q in t.split(';'): par[f('t:'+q)]=f('p:'+p)
    r=x.pmcid.map(lambda p:f('p:'+p)); return pd.factorize(r)[0]
def dl(g,v,c):
    'DerSimonian-Laird; g,v length m; c = B x m multiplicities -> est, se, tau2 (B,)'
    c=np.atleast_2d(c).astype(float); w=c/v; W=w.sum(1); k=c.sum(1)
    with np.errstate(all='ignore'):
        mu=(w@g)/W; Q=(w*(g[None]-mu[:,None])**2).sum(1); C=W-(c/v**2).sum(1)/W; t=np.where(k>1,np.clip((Q-(k-1))/C,0,None),0); t=np.nan_to_num(t)
        w2=c/(v[None]+t[:,None]); mu2=(w2@g)/w2.sum(1); se=np.sqrt(1/w2.sum(1))
    return mu2,se,t
class Pool:
    def __init__(s,e,mink=3,ex=True,seed=1,B_=2000):
        x=expand(e); x=dedupe(x) if ex else x.reset_index(drop=True); x['grp']=groups(x); s.x=x; s.G=x.grp.max()+1; s.R=[]; s.est=[]; rng=np.random.default_rng(seed); s.cnt=rng.multinomial(s.G,np.ones(s.G)/s.G,size=B_)
        boot=[]; rows=[]
        for (t,r,h),z in x.groupby(['tissue','region','hemi']):
            k=z.pmcid.nunique()
            if k<mink: continue
            g,v=z.g.values,z.v.values; m,se,t2=dl(g,v,np.ones(len(z))); b=dl(g,v,s.cnt[:,z.grp.values])[0]; b=np.where(s.cnt[:,z.grp.values].sum(1)>0,b,np.nan); boot.append(b)
            rows.append(dict(tissue=t,region=r,hemi=h,k=k,n_pat=int(z.n_pat.sum()),n_ctl=int(z.n_ctl.sum()),g=m[0],se=se[0],tau2=t2[0],lo=m[0]-1.96*se[0],hi=m[0]+1.96*se[0],I2=max(0,1-(len(z)-1)/max(1e-9,(((g-np.average(g,weights=1/v))**2)/v).sum()))))
        s.tab=pd.DataFrame(rows); s.boot=np.array(boot).T if boot else np.zeros((B_,0))
def profiles():
    p=pd.read_csv(B/'tables/enigma_profiles.csv'); return p.pivot_table(index=['tissue','region','hemi'],columns='disorder',values='d')
def r_(a,b):
    m=np.isfinite(a)&np.isfinite(b); return np.corrcoef(a[m],b[m])[0,1] if m.sum()>2 else np.nan
def rboot(X,y):
    'row-wise correlation with y, missing values allowed'
    M=np.isfinite(X); n=M.sum(1); X0=np.where(M,X,0); Y=np.where(M,y,0); mx=X0.sum(1)/n; my=Y.sum(1)/n; dx=np.where(M,X-mx[:,None],0); dy=np.where(M,y-my[:,None],0); return (dx*dy).sum(1)/np.sqrt((dx**2).sum(1)*(dy**2).sum(1))
def shuffle_null(tab,y,n=5000,seed=2):
    'region names shuffled within tissue class; left and right of a region move together'
    rng=np.random.default_rng(seed); g=tab.g.values; out=np.empty(n); idx={}
    for i,(t,r,h) in enumerate(tab[['tissue','region','hemi']].itertuples(index=False)): idx[(t,r,h)]=i
    T={t:sorted(tab[tab.tissue==t].region.unique()) for t in tab.tissue.unique()}
    for b in range(n):
        yy=np.full(len(g),np.nan)
        for t,rs in T.items():
            for a,c in zip(rs,rng.permutation(rs)):
                for h in 'LR':
                    if (t,a,h) in idx and (t,c,h) in idx: yy[idx[(t,a,h)]]=y[idx[(t,c,h)]]
        out[b]=r_(g,yy)
    return out
def ci(x): x=x[np.isfinite(x)]; return [round(float(q),3) for q in np.percentile(x,[2.5,97.5])]
def compare(P,y,parts=('sub','cort','all'),null=True):
    o={}
    for q in parts:
        m=np.ones(len(P.tab),bool) if q=='all' else (P.tab.tissue==q).values
        if m.sum()<4: continue
        a=P.tab.g.values[m]; b=y[m]; d=dict(regions=int(m.sum()),r=round(float(r_(a,b)),3),ci=ci(rboot(P.boot[:,m],b)),rho=round(float(pd.Series(a).corr(pd.Series(b),method='spearman')),3),slope_g_on_d=round(float(np.polyfit(b,a,1)[0]),2),intercept=round(float(np.polyfit(b,a,1)[1]),3),mean_g=round(float(a.mean()),3),mean_d=round(float(b.mean()),3),bias=round(float((a-b).mean()),3),mae=round(float(np.abs(a-b).mean()),3))
        if null: z=shuffle_null(P.tab[m].reset_index(drop=True),b); d.update(null95=round(float(np.nanpercentile(z,95)),3),p_shuffle=round(float((1+np.nansum(z>=d['r']-1e-12))/(1+np.isfinite(z).sum())),4))
        o[q]=d
    return o
