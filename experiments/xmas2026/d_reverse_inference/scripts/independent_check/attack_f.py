import sys; sys.dont_write_bytecode=True
sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_d/recompute'); from core import *
sys.path.append(D+'/scripts'); import masks
z=np.load(OUT+'/L2.npz'); L,cidx,pid,Lm=z['Lb'],z['cidx'],z['pid'],z['Lm']; cl=[c for c in claims if c['concept'] in ci]; n=len(cl); out={}
def rep(k,LL,s,dropnull=None):
    c,p=cidx[s],pid[s]; W=auc_matrix(LL[s],c,p); r=[round(float(W.mean()),3),*np.round(boot_full(LL[s],c,p),3).tolist(),int(s.sum())]; out[k]=r; print(f'{k:60s}',r,flush=True); return W
al=np.ones(n,bool); W=rep('all',L,al)
print('vocab terms w/ motor|visual|auditory|somato:',[v for v in vocab if any(t in v.split() for t in ('motor','visual','auditory','somatosensory'))][:60])
anat={'motor_execution':['motor'],'visual_perception':['visual'],'auditory':['auditory'],'somatosensory':['somatosensory']}
s=~np.isin(cidx,[ci[k] for k in anat]); rep('drop the 4 concepts named after cortex (claims and null)',L,s)
C2=C.copy()
for k,rm in anat.items():
    j=ci[k]; ts=[t for t in con.terms[j].split('|') if t not in rm]; C2[:,j]=np.asarray((F[:,[vi[t] for t in ts]]>0.001).sum(1)).ravel()>0
    print(k,'studies',C[:,j].sum(),'->',C2[:,j].sum(),'claims',(cidx==j).sum(),'their AUC',W[cidx==j].mean().round(3))
E=Eng(); L2=np.array([E.logbf(c['peaks_mni'] if c['peaks_mni'] else masks.points(c['region_id'],c['hemi']),exrow(c['pid']),CC=C2) for c in cl]); rep('anatomical words removed from those 4 tag lists',L2,al); np.save(OUT+'/L_noanat.npy',L2)
s=~np.isin([c['domain'] for c in cl],['perception','motor']); rep('drop all perception and motor claims',L,s)
# differences quoted in README as no better
rng=np.random.default_rng(8); u,inv=np.unique(pid,return_inverse=True)
def diff(k,a,b):
    d=[]
    for _ in range(3000): w=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))[inv]*1.; d.append((W*w)[a].sum()/w[a].sum()-(W*w)[b].sum()/w[b].sum())
    out[k]=[round(float(W[a].mean()-W[b].mean()),3),*np.nanpercentile(d,[2.5,97.5]).round(3).tolist()]; print(k,out[k])
cit=np.array([bool(c['cited']) for c in cl]); st=np.array([c['strength'] for c in cl]); diff('cited - uncited',cit,~cit); diff('asserted - hedged',st=='asserted',st=='hedged')
off=np.array([c['family'] for c in cl]); 
print('equal weight per paper (claim-weighted null)',np.mean([W[pid==p].mean() for p in u]).round(3))
# can attention ever score well
G=masks.GMPTS[::4]; LG=np.array([E.logbf(p[None])[[ci['attention'],ci['spatial_attention'],ci['cognitive_control'],ci['emotion'],ci['visual_perception']]] for p in G]); LGa=np.array([E.logbf(p[None]) for p in G[::4]]); a=ci['attention']; rk=(LGa>LGa[:,[a]]).sum(1)+1
print('max / 99th pct BF over GM, attention etc',np.exp(LG.max(0)).round(2),np.exp(np.percentile(LG,99,axis=0)).round(2),'attention best rank',rk.min(),'share of GM where attention ranks top 12:',(rk<=12).mean().round(3))
json.dump(out,open(OUT+'/attack_f.json','w'),indent=1)
