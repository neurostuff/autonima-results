import sys; sys.dont_write_bytecode=True
sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_d/recompute'); from core import *
import re
z=np.load(OUT+'/L2.npz'); L,Lm,cidx,pid=z['Lb'],z['Lm'],z['cidx'],z['pid']; cl=[c for c in claims if c['concept'] in ci]; n=len(cl); g=np.arange(n); real=L[g,cidx]
X=L[:,cidx]; off=pid[:,None]!=pid[None]; u,inv=np.unique(pid,return_inverse=True); rng=np.random.default_rng(5); out={}
WB=[np.ones(n)]+[np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))[inv].astype(float) for _ in range(1000)]
def cmpk(a,b): return (a>b+1e-9)+.5*(np.abs(a-b)<=1e-9)
def claimw(K,V,sub=None):
    """each claim i weight 1, mean over valid j; paper bootstrap on both sides"""
    sub=np.ones(n,bool) if sub is None else sub; K=(K*V)[sub]; V=V[sub].astype(float); r=[]
    for w in WB:
        d=V@w; o=d>0; ww=w[sub]*o; r.append((np.divide(K@w,d,out=np.zeros_like(d),where=o)*ww).sum()/max(ww.sum(),1e-9))
    return [round(float(x),3) for x in (r[0],*np.percentile(r[1:],[2.5,97.5]))]+[int((V.sum(1)>0).sum())]
def show(k,v): out[k]=v; print(f'{k:62s}',v,flush=True)
K=cmpk(real[:,None],X); show('primary',claimw(K,off))
# ---- (a) margins
def auc_of(c,cols=None): 
    r=L[g,c]; X_=L[:,c]; return ((cmpk(r[:,None],X_)*off).sum(1)/off.sum(1)).mean()
a0=auc_of(cidx); free=np.array([auc_of(rng.permutation(cidx)) for _ in range(500)])
blocks=[np.where(pid==p)[0] for p in u]
def blk():
    o=rng.permutation(len(u)); s=np.concatenate([cidx[blocks[k]] for k in o]); c=np.empty(n,int); c[np.concatenate(blocks)]=np.roll(s,rng.integers(n)); return c
bl=np.array([auc_of(blk()) for _ in range(500)])
show('perm both margins, claim-level: null mean, sd, max',[free.mean().round(3),free.std().round(4),free.max().round(3)]); show('perm both margins, paper blocks: null mean, sd, max',[bl.mean().round(3),bl.std().round(4),bl.max().round(3)])
show('concept-matched: same concept at other papers claimed locations',claimw(cmpk(real[:,None],L[:,cidx].T),off))
DD=real[:,None]+real[None]-X-X.T; show('2x2 swap (location AND concept main effects cancel)',claimw(cmpk(DD,0),off&(cidx[:,None]!=cidx[None])))
nT=C.sum(0); nr=np.abs(np.log(nT[cidx][:,None]/nT[cidx][None]))<np.log(1.5); show('null = other-paper concepts with study count within 1.5x',claimw(K,off&nr&(cidx[:,None]!=cidx[None])))
# ---- (b) design leakage
P={x['pid']:x for x in sample}; Tf=C.astype(float); phi=np.corrcoef(Tf.T); np.fill_diagonal(phi,1)
des=[[ci[d] for d in c['designed'] if d in ci] for c in cl]; terms=[t.split('|') for t in con.terms]
def intext(j,s): s=re.sub(r'[^a-z0-9 ]',' ',s.lower()); return any(re.search(r'\b'+re.escape(t)+r'\b',s) for t in terms[j])
isdes=np.array([c in d for c,d in zip(cidx,des)]); mx=np.array([max([phi[c,k] for k in d],default=0) for c,d in zip(cidx,des)])
dd=np.array([dom[con.concept[c]] in {dom[con.concept[k]] for k in d} for c,d in zip(cidx,des)])
tit=np.array([intext(c,P[p]['title']) for c,p in zip(cidx,pid)]); ab=np.array([intext(c,P[p]['title']+' '+P[p]['abstract']) for c,p in zip(cidx,pid)])
for k,s in {'drop claims that ARE a designed concept':~isdes,'drop phi>=.10 with designed':mx<.10,'drop phi>=.05 with designed':mx<.05,'drop concept term in title':~tit,'drop concept term in title or abstract':~ab,'only concept term in title/abstract':ab,'drop same domain':~dd,'STRICT: not domain, phi<.05, not title/abstract':~dd&(mx<.05)&~ab}.items(): show(k+f' n={s.sum()} papers={len(set(pid[s]))}',claimw(K,off,s))
s=~dd&(mx<.05)&~ab; show('  same, STRICT, 2x2 swap',claimw(cmpk(DD,0),off&(cidx[:,None]!=cidx[None]),s))
# design-matched null: other papers sharing a designed concept / domain
sd=[set(d) for d in des]; ddm=[{dom[con.concept[k]] for k in d} for d in des]
sh=np.array([[bool(a&b) for b in sd] for a in sd]); shd=np.array([[bool(a&b) for b in ddm] for a in ddm]); dif=cidx[:,None]!=cidx[None]
show('null from papers sharing a DESIGNED CONCEPT (distinct)',claimw(K,off&sh&dif)); show('null from papers sharing a designed domain (distinct)',claimw(K,off&shd&dif)); show('null from papers sharing NO designed domain (distinct)',claimw(K,off&~shd&dif))
# within paper
reg=np.array([c['region_id'] for c in cl]); fam=np.array([str(c['family']) for c in cl]); same=pid[:,None]==pid[None]
V=same&dif&(reg[:,None]!=reg[None]); show('WITHIN PAPER: own process vs process same paper gave other region',claimw(K,V))
Vc=V&(~np.array([[ (reg[j],cidx[i]) in {(reg[k],cidx[k]) for k in blocks[inv[i]]} for j in range(n)] if False else [False]*n for i in range(n)]))
# exclude pairs where that other process is ALSO claimed for this region by the same paper (true ties of claim)
pairset={(p,r,c) for p,r,c in zip(pid,reg,cidx)}; also=np.array([[same[i,j] and (pid[i],reg[i],cidx[j]) in pairset for j in range(n)] for i in range(n)]); V2=V&~also
show('WITHIN PAPER, other process not also claimed for region',claimw(K,V2)); show('  same, 2x2 swap',claimw(cmpk(DD,0),V2&~also.T))
show('  same, on region masks',claimw(cmpk(Lm[g,cidx][:,None],Lm[:,cidx]),V2&np.isfinite(Lm[:,0])[:,None]))
el=(V2.sum(1)>0); show('  cross-paper AUC for these same claims',claimw(K,off,el))
def wp(c): 
    r=L[g,c]; K_=cmpk(r[:,None],L[:,c]); d=V2.sum(1); return ((K_*V2).sum(1)[el]/d[el]).mean()
o0=wp(cidx); nul=[]
for _ in range(500):
    c=cidx.copy()
    for b in blocks: c[b]=rng.permutation(c[b])
    # recompute with validity by new labels
    df_=c[:,None]!=c[None]; ps={(p,r,q) for p,r,q in zip(pid,reg,c)}; v=same&df_&(reg[:,None]!=reg[None]); r=L[g,c]; K_=cmpk(r[:,None],L[:,c])*v; d=v.sum(1); m=d>0; nul.append((K_.sum(1)[m]/d[m]).mean())
show('within-paper label permutation: null mean, sd, p',[np.mean(nul).round(3),np.std(nul).round(3),float((np.array(nul)>=claimw(K,V)[0]).mean())])
# equal weight per paper within-paper
pp=[]
for b in blocks:
    v=V2[np.ix_(b,b)]
    if v.any(): d=v.sum(1); m=d>0; pp.append(((K[np.ix_(b,b)]*v).sum(1)[m]/d[m]).mean())
pp=np.array(pp); bb=[pp[rng.integers(0,len(pp),len(pp))].mean() for _ in range(4000)]; show(f'within paper, equal weight per paper ({len(pp)} papers)',[pp.mean().round(3),*np.percentile(bb,[2.5,97.5]).round(3)])
# designed process at the same location
Dm=np.array([np.mean([cmpk(real[i],L[i,k]) for k in d if k!=cidx[i]]) if any(k!=cidx[i] for k in d) else np.nan for i,d in enumerate(des)]); show('inferred beats a designed process of its own paper, own location',[np.nanmean(Dm).round(3),*boot(Dm,pid).round(3)])
desAUC=np.array([np.mean([((cmpk(L[i,k],X[i])*off[i]).sum()/off[i].sum()) for k in d]) if d else np.nan for i,d in enumerate(des)]); show('AUC of the DESIGNED process at the claimed location (same null)',[np.nanmean(desAUC).round(3),*boot(desAUC,pid).round(3)])
json.dump(out,open(OUT+'/attack_ab.json','w'),indent=1,default=float)
