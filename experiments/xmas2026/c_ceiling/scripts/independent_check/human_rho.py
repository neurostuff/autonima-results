from blind import *
import pandas as pd
T='/home/user/autonima-results/experiments/xmas2026/c_ceiling/'; m=pd.read_csv(T+'tables/second_team_paper_matches.csv'); s2=pd.read_csv(T+'tables/second_teams.csv')
for pr in m.pair.unique():
    r=s2[(s2.pair==pr)&s2.comparison.str.startswith('second')].iloc[0]; d={}
    for x in m[m.pair==pr].itertuples():
        key=x.matched if isinstance(x.matched,str) and x.matched else 'second:'+x.second_paper; d.setdefault(key,0); d[key]+=x.n_exp
    ix,M=rows(T+f'work/second_{pr}.npz'); S={k:[ix[f's{i}_{j}'] for j in range(n) if f's{i}_{j}' in ix] for i,(k,n) in enumerate(d.items())}
    E,EM,_,_=load(r.project,r.target); al=pd.read_csv(T+'tables/expert_id_aliases.csv',dtype=str); al={(a,b):c for a,b,c in zip(al.project,al.expert_id,al.pmid) if isinstance(c,str)}
    E={al.get((r.project,k),k):v for k,v in E.items()}; new=[k for k in S if k not in E and S[k]]; assert len(S)==r.n_other,(len(S),r.n_other)
    zE=zmap(EM,fl(E,list(E))); n=len(new); obs=cc(zE,zmap(M,fl(S,new))); print(pr,'n new',n,'r(E,new) %.3f'%obs,'model rho=1 %.3f'%mod(r.theta,len(E),n,0),'rho %.2f'%(obs/mod(r.theta,len(E),n,0)))
    # E-minus-shared vs second's new papers: neither team used the other's
    rng=np.random.default_rng(0); q=[cc(zE_,zmap(EM,fl(E,o[:n]))) for o in (rng.permutation(list(E)) for _ in range(100)) for zE_ in [zmap(EM,fl(E,o[n:]))]]
    print('    same-size random expert subsets vs rest: r %.3f sd %.3f'%(np.mean(q),np.std(q)))
    if n>=10:
        h=n//2; rr=[cc(zmap(M,fl(S,o[:h])),zmap(M,fl(S,o[h:]))) for o in (rng.permutation(new) for _ in range(80))]; t2=inv(np.mean(rr),h,n-h,0); rel=lambda t,k:k*t/(1+k*t)
        print('    theta of new papers %.4f (benchmark %.4f); rho with own noise %.2f; contrasts per paper new %.2f bench %.2f'%(t2,r.theta,obs/np.sqrt(rel(r.theta,len(E))*rel(t2,n)),np.mean([len(S[k]) for k in new]),np.mean([len(v) for v in E.values()])))
        print('    active vox/paper new %.4f bench %.4f'%(np.mean([np.mean(np.asarray(M[S[k]].sum(0))>0) for k in new]),np.mean([np.mean(np.asarray(EM[v].sum(0))>0) for v in E.values()])))
