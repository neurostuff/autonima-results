"""All 'wrong' analyses removed v the same number of random ones; kept-only v random same size. Disjoint."""
from mylib import *; import pandas as pd, pickle
from joblib import Parallel, delayed
from attack2_sum_ci import ci
F='/home/user/autonima-results/experiments/xmas2026/f_audit/work/'
def work(p):
    T=[t for t in pickle.load(open(F+'scored_initial.pkl','rb')) if t['p']==p]; r=RUNS[p]
    mp,mi=lib(W+f'run_{p}__{r}.npz'); mg,gi=lib(W+f'gold_{p}.npz'); m=sp.vstack([mp,mg]).tocsr(); np_=mp.shape[0]; gid={np_+i:k for k,i in gi.items()}
    d=pickle.load(open(F+f'dec_{p}__{r}.pkl','rb')); owner=collections.defaultdict(set)
    for pm,L in d['gold'].items():
        for a in L: owner[a].add(pm)
    U=lambda L:set().union(*L) if len(L) else set(); fit=lambda R: fitrows(m[sorted(R)]) if R else None; out=[]
    for t in T:
        S=t['S']; rng=np.random.default_rng(9); rows=set(t['rows']); gids=[np_+gi[a] for a,mm in d['member'].items() if t['g'] in mm and a in gi]
        paper={k:{s.pmid} for s in S.itertuples() for k in s.cur|s.truth if k<np_}; pap=lambda k: owner[gid[k]] if k>=np_ else paper.get(k,{'?'})
        D=U([c-x for c,x in zip(S.cur,S.truth)]); A=U([x-c for c,x in zip(S.cur,S.truth)]); ents=sorted({tuple(sorted(owner[gid[g]])) for g in gids})
        for fr in (.5,.1):
            for s in range(15):
                o=rng.permutation(len(ents)); bp=U([set(ents[i]) for i in o[:max(1,round(len(ents)*fr))]]); ref=fit({g for g in gids if owner[gid[g]]&bp}); cut=lambda R:{k for k in R if not pap(k)&bp}
                b=cut(rows); kept=b-D; wr=b&D; n=min(len(kept),len(wr)); z=rng.permutation(sorted(b))
                e=dict(project=p,target=t['c'],frac=fr,n_kept=len(kept),n_wrong=len(wr),kept=r2(fit(kept),ref),rand_kept=r2(fit(set(z[:len(kept)].tolist())),ref))
                if n>=3: e.update(k_eq=r2(fit(set(rng.permutation(sorted(kept))[:n].tolist())),ref),w_eq=r2(fit(set(rng.permutation(sorted(wr))[:n].tolist())),ref))
                ad=cut(A); nn=len(ad)
                if nn>=3 and len(wr)>=nn: e.update(a_eq=r2(fit(ad),ref),w_a=r2(fit(set(rng.permutation(sorted(wr))[:nn].tolist())),ref))
                out.append(e)
    return out
if __name__=='__main__':
    X=pd.DataFrame([x for r in Parallel(3)(delayed(work)(p) for p in RUNS) for x in r]); X.to_csv('attack3.csv',index=False); X=X.groupby(['project','target','frac']).mean(numeric_only=True)
    for fr in (.5,.1):
        Y=X.xs(fr,level='frac'); print(fr,Y.mean().round(3).to_dict()); print('  kept - random same n',ci(Y.kept-Y.rand_kept)); print('  kept - wrong, equal n',ci(Y.k_eq-Y.w_eq)); print('  missed(added) - wrong, equal n',ci(Y.a_eq-Y.w_a))
