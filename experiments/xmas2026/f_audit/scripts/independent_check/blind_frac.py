from mylib import *; import pandas as pd
from joblib import Parallel, delayed
from blind import comps
def work(p):
    r=Run(p); out=[]
    for gc,pc in r.pairs:
        pipe,gold=r.target(gc,pc); rng=np.random.default_rng(7); cand=set(r.dec)|set(pipe); cs=comps(gold)
        P=lambda x:[i for pm in x for i in pipe[pm]]; G=lambda ks:[i for k in ks for i in gold[k]]
        for fr in (.1,.2,.35,.5):
            for s in range(25):
                o=rng.permutation(len(cs)); h=max(1,round(len(cs)*fr)); B=[k for i in o[:h] for k in cs[i]]; A=[k for i in o[h:] for k in cs[i]]
                bp={x for k in B for x in k}; ap={x for k in A for x in k}; ref=fitrows(r.mg[G(B)])
                base=[x for x in pipe if x not in bp]; kp=[x for x in base if x in ap]; ms=[k for k in A if any(x in cand for x in k) and not any(x in pipe for x in k)]
                nt=len(kp)+len(ms); q=[base[i] for i in rng.permutation(len(base))[:nt]]
                out.append(dict(project=p,target=gc,frac=fr,before=r2(fitrows(r.mp[P(base)]),ref),after=r2(fitrows(r.mp[P(kp)],r.mg[G(ms)]),ref),only_add=r2(fitrows(r.mp[P(base)],r.mg[G(ms)]),ref),before_eq=r2(fitrows(r.mp[P(q)]),ref),allA=r2(fitrows(r.mg[G(A)]),ref),n_before=len(P(base)),n_after=len(P(kp))+len(G(ms))))
    return out
D=pd.DataFrame([x for o in Parallel(3)(delayed(work)(p) for p in RUNS) for x in o]); D.to_csv('blind_frac.csv',index=False)
T=D.groupby(['project','target','frac']).mean(numeric_only=True).reset_index(); T['diff']=T.after-T.before; T['ratio']=T.after/T.before
print(T.groupby('frac')[['before','after','only_add','before_eq','allA','n_before','n_after','diff']].mean().round(3))
print(T.groupby(['frac','project'])['diff'].mean().unstack(0).round(3))
