import pandas as pd, numpy as np
d=pd.read_csv('blind.csv'); rng=np.random.default_rng(1)
def pools(x,C):
    o,c=x.obs_r2.values,x[C].values; g=x.groupby('project',sort=False)
    pm=lambda v:v.groupby(x.project).mean().mean()
    return dict(ratio_targets=o.mean()/c.mean(), meanratio_targets=(o/c).mean(), median=np.median(o/c), geo=np.exp(np.log(o/c).mean()), ratio_projects=pm(x.obs_r2)/pm(x[C]), meanratio_projects=pm(x.obs_r2/x[C]), ratio_r=np.sqrt(o).mean()/np.sqrt(c).mean(), mean_obs=o.mean(), mean_C=c.mean())
ps=d.project.unique(); parts={p:d[d.project==p] for p in ps}
for C in ('C_sub','C_cov'):
  for lab,x0 in (('all27',d),('no PTSD',d[d.project!='vbm_of_ptsd'])):
    f=pools(x0,C); B=[]
    pp=[p for p in ps if p in set(x0.project)]
    for _ in range(400):
        s=rng.choice(pp,len(pp)); y=pd.concat([parts[p].assign(project=f'{p}_{i}') for i,p in enumerate(s)],ignore_index=True); B.append(pools(y,C))
    B=pd.DataFrame(B)
    print(C,lab); 
    for m in f: print('   %-20s %.3f  [%.3f, %.3f]'%(m,f[m],*np.percentile(B[m],[2.5,97.5])))
