import pandas as pd,numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
U=pd.read_csv('blind_usual.csv'); D=pd.read_csv('blind_splits.csv')
print(U.round(3).to_string())
T=D.groupby(['project','target']).mean(numeric_only=True).drop(columns='split'); print(T.round(3).to_string())
def ci(x):  # x: Series indexed project
    g=x.groupby(level=0).mean(); rng=np.random.default_rng(0); b=[np.mean(rng.choice(g.values,len(g))) for _ in range(4000)]
    n=len(g); from scipy.stats import t; h=t.ppf(.975,n-1)*g.std()/n**.5
    return f"tmean {x.mean():+.3f} | project-mean {g.mean():+.3f} boot [{np.percentile(b,2.5):+.3f},{np.percentile(b,97.5):+.3f}] t [{g.mean()-h:+.3f},{g.mean()+h:+.3f}] proj>0 {(g>0).sum()}/{n} targets>0 {(x>0).sum()}/{len(x)}"
Uu=U.set_index(['project','target'])
print('\nUSUAL before %.3f after %.3f after_pipecoords %.3f only_remove %.3f only_add %.3f'%tuple(U[c].mean() for c in ['before','after','after_pipecoords','only_remove','only_add']))
print('usual change',ci(Uu.after_pipecoords-Uu.before))
print('\nDISJOINT means'); print(T.mean().round(3).to_string())
for a,b in [('after','before'),('after_goldcoords','before'),('only_remove','before'),('only_add','before'),('before_eqpapers','before'),('before_eqvolume','before'),('after','before_eqpapers'),('after','before_eqvolume'),('after','wrong_eqpapers'),('before_eqpapers','wrong_eqpapers')]:
    print(f'{a} - {b}:',ci((T[a]-T[b]).dropna()))
