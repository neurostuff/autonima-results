import pandas as pd, numpy as np
b=pd.read_csv('blind.csv'); T='/home/user/autonima-results/experiments/xmas2026/c_ceiling/tables/'
c=pd.read_csv(T+'ceiling.csv'); m=b.merge(c,on=['project','target'])
m['lab']=m.project.str[:8]+'/'+m.target.str[:12]
print(m[['lab','nE','n_expert','nP','n_pipeline','k','shared','obs_r2','r2_obs','theta_sub','theta','theta_cov','C_sub','C','C_cov','NP_sub','NP_x','NP_y','NP_cov'] if 'NP_x' in m else ['lab','nE','nP','k','shared','obs_r2','r2_obs','theta_sub','theta','theta_cov','C_sub','C','C_cov','NP_sub','NP','NP_cov','se_logNP','C_pipeline_noise']].round(3).to_string())
print('means',m[['C_sub','C','C_cov']].mean())
s=pd.read_csv(T+'split_half_curve.csv'); s=s[s.project!='dementia']
# theta vs m slope per target
sl=[]
for (p,t),g in s.groupby(['project','target']):
    g=g[g.theta>1e-6]
    if len(g)>2: sl.append((p[:8]+'/'+t[:12],g.n.iloc[0],np.polyfit(np.log(g.m),np.log(g.theta),1)[0],g[g.is_half].theta.iloc[0],g[~g.is_half].theta.iloc[len(g)//2-1]))
sl=pd.DataFrame(sl,columns='lab n slope th_half th_mid'.split()); print(sl.round(3).to_string()); print(sl.slope.median(),(sl.slope>0).mean())
q=pd.read_csv(T+'check_design.csv'); q=q[q.contamination==0]; print(q[['project','target','n1','k1','a1','r2_direct','r2_sd','r2_model','np_ratio_of_means']].to_string())
import json; print(open(T+'pooled.json').read()); print(open(T+'sensitivity.json').read())
