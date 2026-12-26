import sys; sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_d/recompute')
from core import *
print('studies',nS,'with coords',hascoord.sum(),'peaks',len(co),'missing terms',missing)
print('own paper found in corpus:',sum(exrow(p) is not None for p in {c['pid'] for c in claims}),'of',len({c['pid'] for c in claims}))
res={}
def run(name,field='peaks_mni',**kw):
    ek={k:kw[k] for k in ('r','convert','k0') if k in kw}; E=Eng(**ek)
    cl=[c for c in claims if c[field] and c['concept'] in ci]
    pid=np.array([c['pid'] for c in cl]); cidx=np.array([ci[c['concept']] for c in cl])
    L=np.array([E.logbf(c[field],None if kw.get('keepown') else exrow(c['pid'])) for c in cl])
    W=auc_matrix(L,cidx,pid); Wd=auc_matrix(L,cidx,pid,True)
    r=L[np.arange(len(cl)),cidx]
    nul=np.concatenate([L[i,cidx[pid!=pid[i]]] for i in range(len(cl))])
    res[name]=dict(n=len(cl),papers=len(set(pid)),auc=W.mean(),ci=list(boot(W,pid)),ci_full=list(boot_full(L,cidx,pid)),auc_diff=np.nanmean(Wd),ci_diff=list(boot(Wd,pid)),
      auc_eqpaper=float(np.mean([W[pid==p].mean() for p in set(pid)])),bf3=float((r>=np.log(3)).mean()),bf3_null=float((nul>=np.log(3)).mean()),gm=float(np.exp(r.mean())),gm_null=float(np.exp(nul.mean())))
    print(name,{k:(np.round(v,3).tolist() if not isinstance(v,int) else v) for k,v in res[name].items()},flush=True)
    if name=='primary': np.savez(OUT+'/s1_L.npz',L=L,cidx=cidx,pid=pid,cid=[c['cid'] for c in cl])
run('primary')
run('peaks_as_printed',field='peaks_raw')
run('no_tal_conversion',convert=False)
run('own_paper_kept',keepown=True)
run('r6',r=6); run('r10',r=10)
json.dump(res,open(OUT+'/stage1.json','w'),indent=1,default=float)
