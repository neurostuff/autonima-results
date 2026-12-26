import sys; sys.dont_write_bytecode=True
sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_d/recompute'); from core import *
sys.path.append(D+'/scripts'); import masks
E=Eng(); cl=[c for c in claims if c['concept'] in ci]; n=len(cl)
pid=np.array([c['pid'] for c in cl]); cidx=np.array([ci[c['concept']] for c in cl]); ow=[exrow(p) for p in pid]
Lb=np.array([E.logbf(c['peaks_mni'] if c['peaks_mni'] else masks.points(c['region_id'],c['hemi']),o) for c,o in zip(cl,ow)])
Lm=np.array([E.logbf(p,o) if (p:=masks.points(c['region_id'],c['hemi'])) is not None else np.full(113,np.nan) for c,o in zip(cl,ow)])
T=pd.read_csv(D+'/scripts/textbook_pairs.tsv',sep='\t'); tj=np.array([ci[c] for c in T.concept])
Lt=np.array([E.logbf(masks.points(r.region,r.hemi)) for r in T.itertuples()])
R=np.random.default_rng(11)
pts=[masks.points(r.region,r.hemi) for r in T.itertuples()]
Lp=np.array([[E.logbf(p[R.integers(len(p))][None]) for _ in range(40)] for p in pts])
np.savez(OUT+'/L2.npz',Lb=Lb,Lm=Lm,Lt=Lt,Lp=Lp,cidx=cidx,pid=pid,tj=tj,haspk=np.array([bool(c['peaks_mni']) for c in cl]))
th=np.load(D+'/work/L.npy'); print('max abs diff vs their L.npy',np.nanmax(np.abs(th-Lb)),np.median(np.abs(th-Lb)))
W=auc_matrix(Lb,cidx,pid); print('AUC all',W.mean(),boot(W,pid),boot_full(Lb,cidx,pid))
ok=np.isfinite(Lm[:,0]); W=auc_matrix(Lm[ok],cidx[ok],pid[ok]); print('AUC masks',ok.sum(),W.mean(),boot_full(Lm[ok],cidx[ok],pid[ok]))
print('phi-own by pmid vs doi:',sum(row.get(pmid[p]) is not None for p in set(pid)),sum(exrow(p) is not None for p in set(pid)))
# hemisphere / talairach data checks
P={x['pid']:x for x in sample}; mis=0;tot=0; dif=[];
for c in cl:
    if c['peaks_mni'] and c['hemi'] in 'LR':
        x=np.array(c['peaks_mni'])[:,0]; tot+=1; mis+=int(((x>4) if c['hemi']=='L' else (x<-4)).any())
    if P[c['pid']]['space']=='TAL' and c['peak_ids']:
        K={p['id']:p['xyz'] for p in P[c['pid']]['peaks']}; z=np.array([K[k] for k in c['peak_ids']]); m=(np.c_[z,np.ones(len(z))]@Mi.T)[:,:3]; dif.append(np.abs(m-np.array(c['peaks_raw'])).max())
print('LR-labelled claims with a peak on the wrong side',mis,'of',tot,'| TAL reconversion max diff',max(dif),len(dif))
sp=np.array([P[p]['space'] for p in pid]); W=auc_matrix(Lb,cidx,pid)
for s in ('MNI','TAL','UNKNOWN'): print(s,(sp==s).sum(),W[sp==s].mean())
con_n=C.sum(0); k=ci['interoception']; print('interoception studies',con_n[k],'claims n studies<100:',(con_n[cidx]<100).mean())
for reg in ('anterior_insula','posterior_insula'):
    for k0 in (10,0.01):
        L=Eng(k0=k0).logbf(masks.points(reg,'B')); print(reg,k0,'intero BF',np.exp(L[k]).round(2),'rank',(L>L[k]).sum()+1,'top',[(con.concept[j],round(float(np.exp(L[j])),2)) for j in np.argsort(-L)[:4]])
