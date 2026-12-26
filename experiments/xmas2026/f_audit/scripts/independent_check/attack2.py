"""(a) removals by kind of evidence, against random removals of the same number; (b) does 'most foci' list what the map leans on; (c) stopping rule recomputed."""
from mylib import *; import pandas as pd, pickle
from joblib import Parallel, delayed
F='/home/user/autonima-results/experiments/xmas2026/f_audit/work/'
def work(p):
    T=[t for t in pickle.load(open(F+'scored_initial.pkl','rb')) if t['p']==p]; r=RUNS[p]
    mp,mi=lib(W+f'run_{p}__{r}.npz'); mg,gi=lib(W+f'gold_{p}.npz'); m=sp.vstack([mp,mg]).tocsr(); np_=mp.shape[0]; gid={np_+i:k for k,i in gi.items()}
    d=pickle.load(open(F+f'dec_{p}__{r}.pkl','rb')); owner=collections.defaultdict(set)
    for pm,L in d['gold'].items():
        for a in L: owner[a].add(pm)
    U=lambda L:set().union(*L) if len(L) else set(); fit=lambda R: fitrows(m[sorted(R)]) if R else None
    A1=[];A2=[];A3=[]
    for t in T:
        S=t['S'].reset_index(drop=True); n=len(S); rng=np.random.default_rng(5); rows=set(t['rows']); inn=(S.state=='in').to_numpy(); foci=S.foci.fillna(0).to_numpy()
        gids=[np_+gi[a] for a,mm in d['member'].items() if t['g'] in mm and a in gi]; gt={pm for g in gids for pm in owner[gid[g]]}
        paper={k:{s.pmid} for s in S.itertuples() for k in s.cur|s.truth if k<np_}; pap=lambda k: owner[gid[k]] if k>=np_ else paper.get(k,{'?'})
        kinds=collections.defaultdict(set); npap=collections.Counter()
        for s in S.itertuples():
            D=s.cur-s.truth
            if not D: continue
            st=d['studies'][s.pmid]; k='same_set' if s.pmid in gt else 'expert_other_set' if s.pmid in d['gold'] else 'pool_rejected' if st['pool'] else 'never_seen'
            kinds[k]|=D; npap[k]+=1
        ents=sorted({tuple(sorted(owner[gid[g]])) for g in gids}); z0=fit(rows)
        for fr in (.5,.1):
            for s in range(15):
                o=rng.permutation(len(ents)); bp=U([set(ents[i]) for i in o[:max(1,round(len(ents)*fr))]]); ref=fit({g for g in gids if owner[gid[g]]&bp}); cut=lambda R:{k for k in R if not pap(k)&bp}
                b=cut(rows); r0=r2(fit(b),ref)
                for k,D in kinds.items():
                    if len(D)<3: continue
                    x=b-D; nn=len(b)-len(x); A1.append(dict(project=p,target=t['c'],frac=fr,kind=k,n=nn,before=r0,drop=r2(fit(x),ref)-r0,rand=r2(fit(set(rng.permutation(sorted(b))[nn:].tolist())),ref)-r0))
        # (b) map change if the 20 listed studies were taken out
        ch=lambda ix:1-r2(z0,fit(rows-U([S.cur[i] for i in ix]))) if rows-U([S.cur[i] for i in ix]) else 1.
        I=np.flatnonzero(inn); fo=np.argsort(-np.where(inn,foci,-1),kind='stable')[:20]; fa=np.argsort(-foci,kind='stable')[:20]; inf=np.argsort(-np.where(inn,S.infl,-1),kind='stable')[:20]
        from scipy.stats import spearmanr
        A2.append(dict(project=p,target=t['c'],n_in=len(I),rho=spearmanr(foci[I],S.infl[I]).statistic if len(I)>3 else np.nan,overlap=len(set(fo)&set(inf))/min(20,len(I)),chance=min(1,20/len(I)),foci_all_in=np.mean(inn[fa]),ch_foci=ch([i for i in fo if inn[i]]),ch_foci_all=ch([i for i in fa if inn[i]]),ch_infl=ch([i for i in inf if inn[i]]),ch_rand=np.mean([ch(rng.permutation(I)[:20]) for _ in range(10)])))
        # (c) stopping: 20 checks by influence x P, then flip 20% of the rest; does the 5th percentile hold?
        D=[c-x for c,x in zip(S.cur,S.truth)];Ad=[x-c for c,x in zip(S.cur,S.truth)]; err=np.array([bool(a or b) for a,b in zip(D,Ad)])
        ck=np.argsort(-(S.infl*S.p_lenient).to_numpy())[:20]; now=(rows-U([D[i] for i in ck]))|U([Ad[i] for i in ck]); left=[i for i in range(n) if i not in set(ck.tolist())]
        zn=fit(now); fin=(now-U([D[i] for i in left]))|U([Ad[i] for i in left]); true=r2(zn,fit(fin)) if fin else 0.
        un=t['A'][~t['A'].sel].groupby('pmid').k.apply(list).to_dict(); pool=sorted(now)
        def X(qi,qo,B=40):
            v=[]
            for _ in range(B):
                R=set(now)
                for i in left:
                    if rng.random()<(qi if inn[i] else qo):
                        if inn[i]: R-=S.cur[i]
                        else: R.add(int(rng.choice(un.get(S.pmid[i]) or pool)))
                v.append(r2(zn,fit(R)) if R else 0.)
            return np.percentile(v,5)
        L=np.array(left); q=err[L].mean(); qi=err[L][inn[L]].mean() if inn[L].any() else 0; qo=err[L][~inn[L]].mean() if (~inn[L]).any() else 0
        A3.append(dict(project=p,target=t['c'],q=q,q_in=qi,q_out=qo,true=true,X20=X(.2,.2),Xq=X(q,q),Xstrata=X(qi,qo)))
    return A1,A2,A3
if __name__=='__main__':
    res=Parallel(3)(delayed(work)(p) for p in RUNS)
    for i,nm in enumerate(('kinds2','lean','stop')): pd.DataFrame([x for r in res for x in r[i]]).to_csv(f'attack2_{nm}.csv',index=False)
    print('done')
