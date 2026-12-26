import pandas as pd,numpy as np,sys
from scipy.stats import t as tt
pd.set_option('display.width',250); pd.set_option('display.max_columns',60)
tier=sys.argv[1]; D=pd.read_csv(f'attack_{tier}.csv'); C=pd.read_csv(f'attack_chk_{tier}.csv')
F='/home/user/autonima-results/experiments/xmas2026/f_audit/tables/'
if tier=='initial':
    s=pd.read_csv(F+'targets_initial.csv'); print('max diff to their before/full', np.abs(C.before.values-s.r2_before.values).max(), np.abs(C.full.values-s.r2_full_lenient.values).max(), C.a.max(), C.b.max())
rng=np.random.default_rng(0)
def ci(x):
    x=x.dropna(); pr=x.index.get_level_values(0); P=pr.unique(); num=x.groupby(pr).sum().reindex(P).values; den=x.groupby(pr).size().reindex(P).values
    c=rng.multinomial(len(P),np.ones(len(P))/len(P),size=5000); b=np.percentile((c@num)/(c@den),[2.5,97.5]); g=num/den; n=len(g); h=tt.ppf(.975,n-1)*g.std(ddof=1)/n**.5
    return f'{x.mean():+.4f} boot[{b[0]:+.4f},{b[1]:+.4f}] proj {g.mean():+.4f} t[{g.mean()-h:+.4f},{g.mean()+h:+.4f}] rev>0 {(g>0).sum()}/{n} maps>0 {(x>0).sum()}/{len(x)}'
T=D.groupby(['project','target','frac']).mean(numeric_only=True)
for fr in (.5,.35,.2,.1):
    X=T.xs(fr,level='frac'); print(f'\n=== held out {fr}: n_before {X.n_before.mean():.0f} n_full {X.n_full.mean():.0f} means:',X[['before','full','thin','add','drop','strict','other']].mean().round(3).to_dict(),'rel change',round(X.full.mean()/X.before.mean()-1,3))
    L=[('full','before'),('strict','before'),('add','before'),('full','thin'),('other','before'),('foci20','before'),('infl20','before'),('random20','before'),('foci20eff','before'),('infl20eff','before'),('foci_in20','before'),('randin20','before'),('lowconf20','before'),('foci20','random20'),('foci_in20','randin20'),('foci_in20','thin_foci'),('foci20s','before'),('infl20s','before'),('random20s','before'),('randin20s','before'),('foci20s','random20s'),('foci_in20s','randin20s')]
    if fr in (.35,.2): L=L[:2]+L[5:8]+L[13:15]
    for a,b in L: print(f'  {a:10s}-{b:10s}',ci(X[a]-X[b]))
    if fr in (.1,.2): print('  r (not squared) full-before',ci(X.r_full-X.r_before),'rel',round(X.r_full.mean()/X.r_before.mean()-1,3))
K=pd.read_csv(f'attack_kinds_{tier}.csv')
k=K.groupby(['project','kind']).agg(papers=('n','size'),analyses=('n','sum')).reset_index().pivot(index='project',columns='kind',values='papers').fillna(0); print(k.astype(int).to_string()); print((k.div(k.sum(1),axis=0)).mean().round(3)); print('pooled share',(k.sum()/k.values.sum()).round(3).to_dict())
