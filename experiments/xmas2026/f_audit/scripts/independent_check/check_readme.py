import pandas as pd,numpy as np
F='/home/user/autonima-results/experiments/xmas2026/f_audit/tables/'
from scipy.stats import t as tt
def tci(x,p):
    g=x.groupby(p).mean(); n=len(g); h=tt.ppf(.975,n-1)*g.std(ddof=1)/n**.5; return f'maps {x.mean():+.3f} | reviews {g.mean():+.3f} t[{g.mean()-h:+.3f},{g.mean()+h:+.3f}] n={n} rev>0 {(g>0).sum()}'
for tier in ('initial','untuned'):
    X=pd.read_csv(F+f'share_{tier}_study_lenient.csv'); X=X[(X.k==20)&(X.avail>=.02)]; W=X.pivot(index=['project','column'],columns='strategy',values='share'); p=W.index.get_level_values(0)
    print(tier,len(W),'maps',p.nunique(),'reviews')
    for a in ('infl_x_p','foci'): print('  share',a,tci(W[a],p))
    for a,b in [('infl_x_p','foci'),('infl_x_p','lowconf'),('foci','lowconf'),('infl_x_p','random_in'),('foci','random_in')]: print('  ',a,'-',b,tci(W[a]-W[b],p))
    d=pd.read_csv(F+f'disjoint_{tier}.csv')
    for a,b in [('full','before'),('full_strict','before'),('add_only','before'),('infl_x_p_20','before'),('foci_20','before'),('random_20','before'),('foci_20','random_20'),('infl_x_p_20','random_20'),('full','before_thinned_to_full_n'),('foci_20','infl_x_p_20')]: print('  disjoint',a,'-',b,tci(d[a]-d[b],d.project))
    R=pd.read_csv(F+'robustness.csv'); R=R[(R.tier==tier)&(R.scenario=='lenient')&(R.subset=='maps of <=40 studies')]; print(R[['subset','targets','projects','share','share_foci','minus_foci','foci_lo','foci_hi']].round(3).to_string())
S=pd.read_csv(F+'stopping_initial_lenient.csv')
for sc in ('lenient','strict'):
    V=pd.read_csv(F+f'stopping_initial_{sc}.csv'); G=V[(V['mode']=='grid')&np.isclose(V.q_true,.2)].set_index(['project','column']).X_true_rate; R=V[(V['mode']=='influence20')&(V.thin==1)].set_index(['project','column']); j=R.join(G.rename('Xq')); ok=j.q_true<=.2; h=j.r2_true>=j.Xq
    print(sc,'n',len(j),'ok',ok.sum(),'held among ok',h[ok].mean(),h[ok].sum(),'held all',h.mean()); 
    if sc=='lenient': print(j[['n_left','q_true','r2_true','Xq']].round(3).to_string())
    c=V[(V['mode']=='random20')&(V.clean==1)]; print('  clean',len(c),c.r2_true.min().round(3)); q=V[V['mode']=='random20']; print('  X_bound median',q.X_bound.median())
C=pd.read_csv(F+'controls_initial.csv'); print('controls add %.3f drop %.3f'%((C.add_missed-C.before).mean(),(C.drop_wrong-C.before).mean()),(C.add_missed-C.before).groupby(C.project).mean().mean(),(C.drop_wrong-C.before).groupby(C.project).mean().mean())
for t in ('initial','untuned'):
    L=pd.read_csv(F+f'leak_split_{t}.csv'); print(t,L[['add_A','add_B','add_random','drop_wrong']].mean().round(4).to_dict())
for t in ('initial','untuned'):
    f=pd.read_csv(F+f'followup_{t}_lenient.csv'); f=f[(f.k==20)&(f.avail>=.02)].pivot(index=['project','column'],columns='strategy',values='share'); print(t,f[['foci_in_map','signed','foci','omit_x_p']].mean().round(3).to_dict(), 'signed-foci',(f.signed-f.foci).mean())
