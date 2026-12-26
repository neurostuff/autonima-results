import pandas as pd, numpy as np
exec(open('attack1.py').read().split("print('taste rho")[0].replace('print(','(lambda *a:None)('))
# human coding fidelity kappa from the real second teams
s=pd.read_csv(T+'second_teams.csv')
for lab in s.comparison.unique():
    x=s[s.comparison==lab]; kt=x.shared*x.theta; x=x.assign(kappa=np.sqrt(x.r2_same_papers)*(kt+1)-kt); print(lab); print(x[['pair','shared','theta','r2_same_papers','kappa','r2_obs','C','NP']].round(3).to_string())
# pipeline coding kappa on shared papers
kt=k*th; kp=np.sqrt(d.r2_shared_coding)*(kt+1)-kt; print('pipeline kappa mean %.2f median %.2f'%(kp.mean(),np.median(kp)))
geo=lambda f:np.minimum(f*np.sqrt(nE*nP),np.minimum(nE,nP))
for lab,kk,n2 in (('pipeline overlap',k,nP),('human overlap .54, pipeline size',geo(.54),nP),('human overlap .54, expert size',.54*nE,nE),('human overlap .46, expert size',.46*nE,nE)):
    for q in (1,.9,.82,.72): 
        c=Crk(1,q,n2,kk); print(lab,'kappa',q,'C %.3f NP %.3f t7 %s'%(c.mean(),o.mean()/c.mean(),np.round(ci(o,c)[1:3],3)))
# percentile claim after correcting ceiling bias
from scipy.stats import norm
m=pd.read_csv(T+'check_design.csv'); m=m[m.contamination==0].set_index(['project','target']).loc[list(zip(d.project,d.target))]
sdz=((m.r2_sd/(2*np.sqrt(m.r2_direct)))/(1-m.r2_direct)).to_numpy()
for f in (1,.976,.973): 
    z=(np.arctanh(np.sqrt(o))-np.arctanh(np.sqrt(C*f)))/sdz; print('ceiling x',f,'below 5th',(norm.cdf(z)<.05).sum(),'above median',(z>0).sum())
q=Crk(1,.82); z=(np.arctanh(np.sqrt(o))-np.arctanh(np.sqrt(q)))/sdz; print('human-like coding .82: below 5th',(norm.cdf(z)<.05).sum(),'above median',(z>0).sum())
