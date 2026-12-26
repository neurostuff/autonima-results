from blind import *
E,EM,P,PM=load('vbm_of_ptsd','nonptsdgtptsd_merged'); ke=list(E); kp=list(P); sh=[k for k in kp if k in E]; ex=[k for k in kp if k not in E]; print('shared',len(sh),'added',ex)
zE=zmap(EM,fl(E,ke)); rng=np.random.default_rng(0)
print('observed',cc(zE,zmap(PM,fl(P,kp)))**2,'expert coding of the 6 shared vs E',cc(zE,zmap(EM,fl(E,sh)))**2)
r=np.array([cc(zE,zmap(EM,fl(E,list(rng.permutation(ke)[:7]))))**2 for _ in range(2000)]); print('7 random expert papers vs full E: mean %.3f, 5-95 %s, share >= observed %.3f'%(r.mean(),np.percentile(r,[5,95]).round(3),(r>=.578).mean()))
r6=np.array([cc(zE,zmap(EM,fl(E,list(rng.permutation(ke)[:6]))))**2 for _ in range(2000)]); print('6 random: mean %.3f share >= actual six %.3f'%(r6.mean(),(r6>=cc(zE,zmap(EM,fl(E,sh)))**2).mean()))
print('foci/active frac per expert paper: shared',np.mean([EM[E[k]].sum()/EM.shape[1] for k in sh]),'others',np.mean([EM[E[k]].sum()/EM.shape[1] for k in ke if k not in sh]))
