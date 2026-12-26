from mylib import *; import pandas as pd, time
from joblib import Parallel, delayed
S=40
def comps(gold):
    """group expert entries that share a paper"""
    par={k:k for k in gold}
    def f(x):
        while par[x]!=x: x=par[x]
        return x
    own={}
    for k in gold:
        for pm in k:
            if pm in own: par[f(k)]=f(own[pm])
            else: own[pm]=k
    g=collections.defaultdict(list)
    for k in gold: g[f(k)].append(k)
    return list(g.values())
def work(p):
    r=Run(p); out=[]; usual=[]
    for gc,pc in r.pairs:
        pipe,gold=r.target(gc,pc); rng=np.random.default_rng(1)
        goldpm={pm for k in gold for pm in k}; cand=set(r.dec)|set(pipe)
        P=lambda pms:[i for pm in pms for i in pipe[pm]]
        G=lambda ks:[i for k in ks for i in gold[k]]
        mp,mg=r.mp,r.mg
        full=fitrows(mg[G(gold)])
        before=fitrows(mp[P(pipe)])
        incand=[k for k in gold if any(pm in cand for pm in k)]
        after=fitrows(mg[G(incand)])                       # expert coordinates for every candidate the experts list
        keep=[pm for pm in pipe if pm in goldpm]; miss=[k for k in incand if not any(pm in pipe for pm in k)]
        after_p=fitrows(mp[P(keep)],mg[G(miss)])           # pipeline coordinates kept for papers both include
        usual.append(dict(project=p,target=gc,n_pipe=len(P(pipe)),pap_pipe=len(pipe),n_gold=len(G(gold)),pap_gold=len(gold),pap_both=len(keep),before=r2(before,full),after=r2(after,full),after_pipecoords=r2(after_p,full),only_remove=r2(fitrows(mp[P(keep)]),full),only_add=r2(fitrows(mp[P(pipe)],mg[G(miss)]),full)))
        cs=comps(gold)
        for s in range(S):
            o=rng.permutation(len(cs)); h=len(cs)//2
            B=[k for i in o[:h] for k in cs[i]]; A=[k for i in o[h:] for k in cs[i]]
            bp={pm for k in B for pm in k}; ap={pm for k in A for pm in k}
            ref=fitrows(mg[G(B)])
            base=[pm for pm in pipe if pm not in bp]                      # map before, no reference paper
            Ac=[k for k in A if any(pm in cand for pm in k)]
            kp=[pm for pm in base if pm in ap]; ms=[k for k in Ac if not any(pm in pipe for pm in k)]
            wrong=[pm for pm in base if pm not in ap]
            d=dict(project=p,target=gc,split=s,exp_before=len(P(base)),exp_after=len(P(kp))+len(G(ms)))
            d['before']=r2(fitrows(mp[P(base)]),ref); d['after']=r2(fitrows(mp[P(kp)],mg[G(ms)]),ref); d['after_goldcoords']=r2(fitrows(mg[G(Ac)]),ref)
            d['only_remove']=r2(fitrows(mp[P(kp)]),ref); d['only_add']=r2(fitrows(mp[P(base)],mg[G(ms)]),ref)
            # equal size, by papers (3 draws) : random papers of the pipeline map, same number of papers as the audited map
            nt=len(kp)+len(ms); e=[];w=[];foc=[]
            for _ in range(3):
                q=[base[i] for i in rng.permutation(len(base))[:nt]]; e.append(r2(fitrows(mp[P(q)]),ref))
                q=[wrong[i] for i in rng.permutation(len(wrong))[:nt]]; w.append(r2(fitrows(mp[P(q)]),ref) if len(q)==nt else np.nan)
                # match on covered volume rather than on papers
                tgt=mp[P(kp)].sum()+mg[G(ms)].sum(); q=[];v=0
                for i in rng.permutation(len(base)):
                    if v>=tgt: break
                    q.append(base[i]); v+=mp[pipe[base[i]]].sum()
                foc.append(r2(fitrows(mp[P(q)]),ref) if v>=.9*tgt else np.nan)
            d['before_eqpapers']=np.mean(e); d['wrong_eqpapers']=np.nanmean(w) if np.isfinite(w).any() else np.nan; d['before_eqvolume']=np.nanmean(foc) if np.isfinite(foc).any() else np.nan
            d['pap_before']=len(base); d['pap_after']=nt
            out.append(d)
    print(p,'done',flush=True)
    return usual,out
if __name__=='__main__':
    t=time.time(); res=Parallel(3)(delayed(work)(p) for p in RUNS)
    U=pd.DataFrame([x for u,_ in res for x in u]); D=pd.DataFrame([x for _,o in res for x in o]); U.to_csv('blind_usual.csv',index=False); D.to_csv('blind_splits.csv',index=False); print(time.time()-t)
