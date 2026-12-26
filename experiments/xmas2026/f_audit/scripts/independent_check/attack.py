"""Their truth sets, my splits and fits. Vary held-out share; add random/in-map baselines; full 20 effective checks."""
from mylib import *; import pandas as pd, pickle, sys
from joblib import Parallel, delayed
tier=sys.argv[1]; NS=int(sys.argv[2]); F='/home/user/autonima-results/experiments/xmas2026/f_audit/work/'
UNT=dict(cue_reactivity="v4",decision_making="v2",dementia="v3",emotion_regulation_2022="v2",executive_function="v1",problem_solving="v1",social="v3",vbm_of_ptsd="v1",vbm_of_substance_use="v2")
runs=RUNS if tier=='initial' else UNT
def r1(a,b): return 0. if a is None or b is None or a.std()==0 or b.std()==0 else float(np.corrcoef(a,b)[0,1])
def work(p):
    T=[t for t in pickle.load(open(F+f'scored_{tier}.pkl','rb')) if t['p']==p]; r=runs[p]
    mp,mi=lib(W+f'run_{p}__{r}.npz'); mg,gi=lib(W+f'gold_{p}.npz'); m=sp.vstack([mp,mg]).tocsr(); np_=mp.shape[0]
    pid={i:k for k,i in mi.items()}; gid={np_+i:k for k,i in gi.items()}
    d=pickle.load(open(F+f'dec_{p}__{r}.pkl','rb')); owner=collections.defaultdict(set)
    for pm,L in d['gold'].items():
        for a in L: owner[a].add(pm)
    paper={}
    for t in T:
        for s in t['S'].itertuples():
            for k in s.cur|s.truth: 
                if k<np_: paper[k]={s.pmid}
    pap=lambda k: owner[gid[k]] if k>=np_ else paper[k]
    fit=lambda R: fitrows(m[sorted(R)]) if R else None
    U=lambda L:set().union(*L) if len(L) else set()
    out=[];chk=[];kinds=[]
    allgold={pm for pm in d['gold']}
    for t in T:
        S=t['S'].reset_index(drop=True); n=len(S); rng=np.random.default_rng(3)
        gids=[np_+gi[a] for a,mm in d['member'].items() if t['g'] in mm and a in gi]
        ref0=fit(set(gids)); cur=U(S.cur); D=[c-x for c,x in zip(S.cur,S.truth)]; A=[x-c for c,x in zip(S.cur,S.truth)]
        chk.append((p,t['c'],r2(fit(cur),ref0),r2(fit((cur-U(D))|U(A)),ref0),len(cur-t['rows']),len(t['rows']-cur)))
        seen=S.seen.to_numpy(bool); gt={pm for g in gids for pm in owner[gid[g]]}
        for i in range(n):
            if D[i]:
                pm=S.pmid[i]; st=d['studies'][pm]
                kinds.append(dict(project=p,target=t['c'],n=len(D[i]),whole=not (S.truth[i]&S.cur[i]),kind='in this expert set, other analysis' if pm in gt else 'expert paper, other set' if pm in allgold else 'expert pool, rejected' if st['pool'] else 'never seen, in year range' if st['in_window'] else 'never seen, outside year range'))
        foci=S.foci.fillna(0).to_numpy(); inn=(S.state=='in').to_numpy()
        ordr=dict(foci=np.argsort(-foci,kind='stable'),foci_in=np.argsort(-np.where(inn,foci,-1),kind='stable'),infl=np.argsort(-(S.infl*S.p_lenient).to_numpy()),infl_s=np.argsort(-(S.infl*S.p_strict).to_numpy()),lowconf=np.argsort(S.conf.fillna(.9).to_numpy()+rng.random(n)*1e-6))
        def after(ix,strict=False):
            ix=[i for i in ix if (seen[i] or not strict)]; return (cur-U([D[i] for i in ix]))|U([A[i] for i in ix])
        cs=[]; own={}; par=list(range(len(gids)))
        def f(x):
            while par[x]!=x:x=par[x]
            return x
        for j,g in enumerate(gids):
            for pm in owner[gid[g]]:
                if pm in own: par[f(j)]=f(own[pm])
                else: own[pm]=j
        gr=collections.defaultdict(list)
        for j in range(len(gids)): gr[f(j)].append(gids[j])
        cs=list(gr.values())
        for fr in (.1,.2,.35,.5):
            for s in range(NS):
                o=rng.permutation(len(cs)); h=max(1,round(len(cs)*fr)); B=[k for i in o[:h] for k in cs[i]]; bp=U([owner[gid[k]] for k in B]); ref=fit(set(B))
                keep=np.array([pm not in bp for pm in S.pmid]); cut=lambda R:{k for k in R if not pap(k)&bp}
                b=cut(cur); e=dict(project=p,target=t['c'],frac=fr,n_before=len(b)); M={'before':b,'full':cut(after(range(n))),'drop':cut(cur-U(D)),'add':cut(cur|U(A)),'strict':cut(after(range(n),True)),'other':set(gids)-set(k for k in gids if owner[gid[k]]&bp)}
                e['n_full']=len(M['full'])
                for nm in ('foci','foci_in','infl','lowconf'):
                    M[nm+'20']=cut(after(ordr[nm][:20])); M[nm+'20eff']=cut(after([i for i in ordr[nm] if keep[i]][:20]))
                M['foci20s']=cut(after(ordr['foci'][:20],True)); M['foci_in20s']=cut(after(ordr['foci_in'][:20],True)); M['infl20s']=cut(after(ordr['infl_s'][:20],True))
                M['random20']=cut(after(rng.permutation(n)[:20])); q=rng.permutation(np.flatnonzero(inn))[:20]; M['randin20']=cut(after(q)); M['randin20s']=cut(after(q,True)); M['random20s']=cut(after(rng.permutation(n)[:20],True))
                nn=min(len(b),len(M['full'])); M['thin']=set(rng.permutation(sorted(b))[:nn].tolist())
                nf=len(M['foci_in20']); M['thin_foci']=set(rng.permutation(sorted(b))[:min(nf,len(b))].tolist())
                for k,v in M.items():
                    z=fit(v); x=r1(z,ref); e[k]=x*x; e['r_'+k]=x
                out.append(e)
    return out,chk,kinds
res=Parallel(3)(delayed(work)(p) for p in RUNS)
pd.DataFrame([x for r in res for x in r[0]]).to_csv(f'attack_{tier}.csv',index=False); pd.DataFrame([x for r in res for x in r[1]],columns=['p','c','before','full','a','b']).to_csv(f'attack_chk_{tier}.csv',index=False); pd.DataFrame([x for r in res for x in r[2]]).to_csv(f'attack_kinds_{tier}.csv',index=False); print('done')
