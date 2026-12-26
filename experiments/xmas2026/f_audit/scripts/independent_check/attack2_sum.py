import pandas as pd,numpy as np
from scipy.stats import t as tt
pd.set_option('display.width',220); pd.set_option('display.max_columns',30)
rng=np.random.default_rng(0)
def ci(x):
    x=x.dropna(); g=x.groupby(level=0).mean(); n=len(g)
    if n<2: return f'{x.mean():+.4f} ({len(x)} maps, 1 review)'
    h=tt.ppf(.975,n-1)*g.std(ddof=1)/n**.5; b=np.percentile([rng.choice(g.values,n).mean() for _ in range(4000)],[2.5,97.5]); return f'maps {x.mean():+.4f} reviews {g.mean():+.4f} boot[{b[0]:+.4f},{b[1]:+.4f}] t[{g.mean()-h:+.4f},{g.mean()+h:+.4f}] n={len(x)}/{n} maps>0 {(x>0).sum()}'
A=pd.read_csv('attack2_kinds2.csv').groupby(['project','target','frac','kind']).mean(numeric_only=True)
for fr in (.5,.1):
    for k in ('pool_rejected','same_set','expert_other_set','never_seen'):
        X=A.xs((fr,k),level=('frac','kind')); print(fr,k,'removed',round(X.n.mean(),1),'| change',ci(X['drop']),'| random same n',round(X['rand'].mean(),4),'| wrong-random',ci(X['drop']-X['rand']))
L=pd.read_csv('attack2_lean.csv').set_index(['project','target']); print(L.round(3).to_string()); B=L[L.n_in>20]; print('maps with >20 in-map studies',len(B)); print(B.mean(numeric_only=True).round(3).to_dict())
print('foci-rand',ci(B.ch_foci-B.ch_rand)); print('infl-foci',ci(B.ch_infl-B.ch_foci)); print('foci(all)-rand',ci(B.ch_foci_all-B.ch_rand)); print('foci_all_in',B.foci_all_in.mean())
S=pd.read_csv('attack2_stop.csv'); S['h20']=S.true>=S.X20; S['hq']=S.true>=S.Xq; S['hs']=S.true>=S.Xstrata; print(S.round(3).to_string()); ok=S.q<=.2; print('X20 held',S.h20[ok].mean(),ok.sum(),'all',S.h20.mean(),'true rate',S.hq.mean(),'strata',S.hs.mean())
