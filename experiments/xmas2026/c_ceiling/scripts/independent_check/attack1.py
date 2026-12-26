import pandas as pd, numpy as np, json
from scipy.stats import t as tdist
T='/home/user/autonima-results/experiments/xmas2026/c_ceiling/tables/'
d=pd.read_csv(T+'ceiling.csv'); b=pd.read_csv('blind.csv').set_index(['project','target']).loc[list(zip(d.project,d.target))]
o,C,th,nE,nP,k=[d[x].to_numpy(float) for x in ('r2_obs','C','theta','n_expert','n_pipeline','shared')]; a=nP-k
print('recompute C maxdiff',np.abs(((th+k/(nE*nP))/np.sqrt((th+1/nE)*(th+1/nP)))**2-C).max())
def ci(num,den,g=d.project,w=None):
    R=num.sum()/den.sum(); e=pd.Series(num-R*den).groupby(g.values).sum().to_numpy(); G=len(e)
    se=np.sqrt(G/(G-1)*(e**2).sum())/den.sum(); q=tdist.ppf(.975,G-1); return R,R-q*se,R+q*se,se
def boot(num,den,se=None,cap=None,n=20000,seed=0):
    r=np.random.default_rng(seed); ix=[np.where(d.project==p)[0] for p in d.project.unique()]; out=[]
    for _ in range(n):
        pk=r.integers(len(ix),size=len(ix)); I=np.concatenate([ix[j] for j in pk]); D=den[I]
        if se is not None: D=D*np.exp(np.concatenate([np.full(len(ix[j]),r.standard_normal()) for j in pk])*se[I])
        if cap: D=np.minimum(D,cap)
        out.append(num[I].mean()/D.mean())
    return np.percentile(out,[2.5,50,97.5]).round(3)
se=d.se_logNP.to_numpy()
print('their interval (project boot + noise)',boot(o,C,se)); print(' noise, ceiling capped at 1',boot(o,C,se,1.)); print(' project boot only',boot(o,C)); print(' cluster-robust t7',np.round(ci(o,C),3))
no=(d.project!='vbm_of_ptsd').to_numpy()
print(' no PTSD t6',np.round(ci(o[no],C[no],d.project[no]),3))
print('bias corrected t7',np.round(np.array(ci(o,C)[:3])/.976,3)); print('blind C_sub t7',np.round(ci(b.obs_r2.to_numpy(),b.C_sub.to_numpy()),3))
# averaging
pm=lambda v:pd.Series(v).groupby(d.project.values).mean().mean()
print('averaging: ratio/means %.3f mean/ratios %.3f median %.3f geo %.3f | projects ratio %.3f mean %.3f | r units %.3f mean r ratio %.3f'%(o.mean()/C.mean(),(o/C).mean(),np.median(o/C),np.exp(np.log(o/C).mean()),pm(o)/pm(C),pm(o/C),np.sqrt(o).mean()/np.sqrt(C).mean(),np.sqrt(o/C).mean()))
print('  noPTSD mean/ratios %.3f projects ratio %.3f; size weighted (nE) %.3f'%((o/C)[no].mean(),pd.Series(o[no]).groupby(d.project[no].values).mean().mean()/pd.Series(C[no]).groupby(d.project[no].values).mean().mean(),(o*nE).sum()/(C*nE).sum()))
rs=np.sqrt(o); print('  r-units t7',np.round(ci(np.sqrt(o),np.sqrt(C)),3)); print('  fisher z ratio %.3f'%(np.arctanh(np.sqrt(o)).mean()/np.arctanh(np.sqrt(C)).mean()))
# taste rho and coding kappa
def Crk(rho,kap,nP=nP,k=k):
    a=nP-k; cov=(k/nP)*(th+kap/nE)+(a/nP)*rho*th; vB=(k/nP)**2*(th+1/np.maximum(k,1e-9))+(a/nP)**2*(th+1/np.maximum(a,1e-9))+2*k*a/nP**2*rho*th
    return (cov/np.sqrt((th+1/nE)*vB))**2
print('check',np.abs(Crk(1,1)-C).max())
print('taste rho (rows) x coding kappa (cols): pooled NP'); ks=(1,.95,.9,.8,.7,.5,0)
print('rho  ',ks)
for r in (1,.95,.9,.8,.7,.5): print(r,[round(o.mean()/Crk(r,q).mean(),3) for q in ks], 'meanC',round(Crk(r,1).mean(),3),'gap share',round((1-Crk(r,1)).mean()/(1-o).mean(),2))
from scipy.optimize import brentq
print('kappa for NP=.90 at rho=1: %.3f ; rho for NP=.90 at kappa=1: %.3f; for NP=1: rho %.3f kappa %.3f'%(brentq(lambda q:o.mean()/Crk(1,q).mean()-.9,0,1),brentq(lambda q:o.mean()/Crk(q,1).mean()-.9,0,1),brentq(lambda q:o.mean()/Crk(q,1).mean()-1,0,1),brentq(lambda q:o.mean()/Crk(1,q).mean()-1,0,1)))
# overlap levels
print('overlap: f, second team size nE | size nP (k<=min): C, NP, share of gap that is ceiling')
for f in (.3,.4,.46,.484,.54,.6,.75,.9):
    c1=Crk(1,1,nE,f*nE); kk=f*np.sqrt(nE*nP); kk=np.minimum(kk,np.minimum(nE,nP)); c2=Crk(1,1,nP,kk)
    print(f,'same size %.3f NP %.3f gap %.2f t7 %s | pipeline size, geo overlap f: %.3f NP %.3f gap %.2f'%(c1.mean(),o.mean()/c1.mean(),(1-c1).mean()/(1-o).mean(),np.round(ci(o,c1)[1:3],2),c2.mean(),o.mean()/c2.mean(),(1-c2).mean()/(1-o).mean()))
print('pipeline geo overlap mean',(k/np.sqrt(nE*nP)).mean())
