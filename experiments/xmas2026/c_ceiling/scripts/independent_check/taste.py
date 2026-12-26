"""How different are two realistic subsets of one expert list? Old half vs new half, against random halves -> implied taste rho."""
from blind import *
import pandas as pd
T='/home/user/autonima-results/experiments/xmas2026/c_ceiling/tables/'; d=pd.read_csv(T+'ceiling.csv'); y=pd.read_csv(T+'expert_years.csv',dtype=str)
yr={(a,b):float(c) for a,b,c in zip(y.project,y.study,y.year) if isinstance(c,str)}
def one(x):
    p,t=x; E,EM,P,PM=load(p,t); ks=np.array(list(E)); v=np.array([yr.get((p,s),np.nan) for s in ks]); v=np.where(np.isnan(v),np.nanmedian(v),v); rng=np.random.default_rng(0); n=len(ks); h=n//2
    zz=lambda I:zmap(EM,fl(E,ks[I])); rr=[cc(zz(o[:h]),zz(o[h:])) for o in (rng.permutation(n) for _ in range(60))]
    ty=[]
    for _ in range(5): o=np.lexsort((rng.random(n),v)); ty.append(cc(zz(o[:h]),zz(o[h:])))
    # random-halves sd gives the noise of one split
    return dict(project=p,target=t,n=n,r_random=np.mean(rr),sd=np.std(rr),r_year=np.mean(ty),rho=np.mean(ty)/np.mean(rr))
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(3) as q: D=pd.DataFrame(q.map(one,[(r.project,r.target) for r in d.itertuples()]))
    D.to_csv('taste.csv',index=False); print(D.round(3).to_string()); print('pooled rho (ratio of means) %.3f; targets n>=50 %.3f; median %.3f; mean z %.2f'%(D.r_year.mean()/D.r_random.mean(),D[D.n>=50].r_year.mean()/D[D.n>=50].r_random.mean(),D.rho.median(),((D.r_year-D.r_random)/D.sd).mean()))
    print(D.groupby('project')[['r_year','r_random']].mean().assign(rho=lambda x:x.r_year/x.r_random).round(3))
