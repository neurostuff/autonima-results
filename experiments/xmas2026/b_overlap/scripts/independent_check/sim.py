"""Own null simulation. usage: sim.py NSIM project:target ..."""
from core import *; import pickle, itertools, time
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial import cKDTree
S=pickle.load(open(OUT/"foci.pkl","rb")); D=pd.read_csv(OUT/"similarity_mine.csv"); TREE=cKDTree(VOX)
def snap(p): return VOX[TREE.query(p)[1]]
def ov(a,b): return len(np.intersect1d(a,b,assume_unique=True))
def sw(R):
    n=d=e=0
    for r in R:
        for i,j in itertools.combinations(range(len(r)),2): n+=ov(r[i],r[j]); g=np.sqrt(len(r[i])*len(r[j])); d+=g; e+=len(r[i])*len(r[j])/V
    return n/d-e/d                      # overlap in excess of chance
def offsets(P):
    o=[]
    for p in P:
        for i,j in itertools.permutations(range(len(p)),2):
            df=p[j][None]-p[i][:,None]; dd=(df**2).sum(-1); k=dd.argmin(1); m=dd.min(1)*4<=144; o.append(df[np.arange(len(k)),k][m])
    o=np.concatenate(o); return o if len(o)>10 else np.zeros((1,3),int)
def draw_copy(sizes,c,off,rng):
    out=[]
    for p in sizes:
        L=[None]*len(p); order=rng.permutation(len(p)); done=[]
        for j in order:
            x=VOX[rng.integers(V,size=p[j])].copy()
            if done and c>0:
                m=rng.random(p[j])<c; k=int(m.sum())
                if k:                                   # copy from one donor contrast each, w/out replacement where possible
                    for q in np.flatnonzero(m):
                        d=L[done[rng.integers(len(done))]]; x[q]=d[rng.integers(len(d))]+off[rng.integers(len(off))]
                    x[m]=snap(x[m])
            L[j]=x; done.append(j)
        out.append(L)
    return out
def clusters_of(P,cut=7.5):                             # average linkage, 15 mm = 7.5 voxels
    res=[]
    for p in P:
        x=np.concatenate(p); lab=np.concatenate([[i]*len(q) for i,q in enumerate(p)])
        c=fcluster(linkage(x,"average"),cut,"distance") if len(x)>1 else np.ones(1,int)
        res.append((x,lab,c,len(p)))
    return res
def draw_cluster(C,together,rng):
    out=[]
    for x,lab,c,k in C:
        key=c if together else c*1000+lab               # independent control: each contrast's part of a cluster moves alone
        u,inv=np.unique(key,return_inverse=True); cen=np.array([x[inv==i].mean(0) for i in range(len(u))])
        y=snap(x-cen[inv]+VOX[rng.integers(V,size=len(u))][inv]); out.append([y[lab==i] for i in range(k)])
    return out
def test(F):
    R=[[row(c) for c in p] for p in F]; a=fit([r for p in R for r in p]); b=fit([merge(p) for p in R]); return a,b
def calib(sizes,off,target,rng,reps):
    grid=[.05,.1,.2,.3,.45,.6,.8]; v=[np.mean([sw([[row(c) for c in p] for p in draw_copy(sizes,c,off,rng)]) for _ in range(reps)]) for c in grid]
    return float(np.interp(target,[0]+v,[0]+grid)),v
if __name__=="__main__":
    n=int(sys.argv[1])
    for a in sys.argv[2:]:
        pr,tg=a.split(":"); f=OUT/f"sim_{pr}__{tg}.csv"
        if f.exists(): continue
        P=S[(pr,tg)]; sizes=[[len(c) for c in p] for p in P]; rng=np.random.default_rng(abs(hash(a))%2**32 if False else sum(map(ord,a))); off=offsets(P); C=clusters_of(P)
        d=D[(D.project==pr)&(D.target==tg[:25])].iloc[0]; full=d.Sw-d.Sw_unif; exc=full-(d.Sb-d.Sb_unif); t=time.time()
        npair=int(d.pairs); reps=max(3,min(60,600//npair)); cf,v=calib(sizes,off,full,rng,reps); ce=float(np.interp(exc,[0]+v,[0,.05,.1,.2,.3,.45,.6,.8]))
        conds={"indep":lambda:draw_copy(sizes,0,off,rng),"copy_excess":lambda:draw_copy(sizes,ce,off,rng),"copy_full":lambda:draw_copy(sizes,cf,off,rng),
               "cluster_together":lambda:draw_cluster(C,True,rng),"cluster_indep":lambda:draw_cluster(C,False,rng)}
        rows_=[]
        for i in range(n):
            for k,fn in conds.items():
                F=fn(); x,y=test(F); rows_.append((k,i,x["nsig"],x["bonf"],x["kmax"],x["pmin"],y["nsig"],y["bonf"],y["kmax"],y["pmin"]))
        r=pd.DataFrame(rows_,columns="cond i sep_nsig sep_bonf sep_kmax sep_pmin mer_nsig mer_bonf mer_kmax mer_pmin".split()); r["c_excess"]=ce; r["c_full"]=cf; r.to_csv(f,index=False)
        # achieved similarity of cluster model
        ach=np.mean([sw([[row(c) for c in p] for p in draw_cluster(C,True,rng)]) for _ in range(reps)])
        g=r.groupby("cond"); print(a,"n",n,"ce %.3f cf %.3f"%(ce,cf),"excess %.3f full %.3f cluster achieved %.3f"%(exc,full,ach),"%.0fs"%(time.time()-t))
        print(pd.DataFrame(dict(sep=g.sep_nsig.apply(lambda x:(x>0).mean()),mer=g.mer_nsig.apply(lambda x:(x>0).mean()),sepB=g.sep_bonf.mean(),merB=g.mer_bonf.mean())).round(4).to_string(),flush=True)
