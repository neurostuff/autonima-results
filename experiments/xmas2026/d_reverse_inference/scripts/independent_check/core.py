"""Independent rebuild. Written blind to 05_score.py / engine.py / masks.py."""
import json, numpy as np, pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
D='/home/user/autonima-results/experiments/xmas2026/d_reverse_inference'
N='/home/user/neurosynth-data/data-neurosynth_version-7_'
OUT='/tmp/claude-0/s/069681506837/scratchpad/verify_d/recompute'
meta=pd.read_csv(N+'metadata.tsv.gz',sep='\t',dtype={'id':str})
co=pd.read_csv(N+'coordinates.tsv.gz',sep='\t',dtype={'id':str})
row={i:k for k,i in enumerate(meta.id)}
co=co[co.id.isin(row)].dropna(subset=['x','y','z'])
study=co.id.map(row).to_numpy()
space=meta.space.to_numpy()
# Lancaster 2007 icbm2tal (pooled/"other") -> invert for tal2mni
M=np.array([[0.9357,0.0029,-0.0072,-1.0423],[-0.0065,0.9396,-0.0726,-1.3940],[0.0103,0.0752,0.8967,3.6475],[0,0,0,1]])
Mi=np.linalg.inv(M)
xyz_raw=co[['x','y','z']].to_numpy(float)
def coords(convert=True):
    x=xyz_raw.copy()
    if convert:
        t=space[study]=='TAL'
        x[t]=(np.c_[x[t],np.ones(t.sum())]@Mi.T)[:,:3]
    return x
F=sparse.load_npz(N+'vocab-terms_source-abstract_type-tfidf_features.npz').tocsc()
vocab=[l.rstrip('\n') for l in open(N+'vocab-terms_vocabulary.txt')]
vi={v:i for i,v in enumerate(vocab)}
con=pd.read_csv(D+'/scripts/concepts.tsv',sep='\t')
missing=[(c,t) for c,ts in zip(con.concept,con.terms) for t in ts.split('|') if t not in vi]
C=np.zeros((len(meta),len(con)),bool)
for j,ts in enumerate(con.terms):
    idx=[vi[t] for t in ts.split('|') if t in vi]
    C[:,j]=np.asarray((F[:,idx]>0.001).sum(1)).ravel()>0
ci={c:j for j,c in enumerate(con.concept)}; dom=dict(zip(con.concept,con.domain))
nS=len(meta)
hascoord=np.zeros(nS,bool); hascoord[study]=True
npk=np.bincount(study,minlength=nS)
class Eng:
    def __init__(s,r=8,convert=True,k0=10,keep=None):
        s.r=r;s.k0=k0;s.tree=cKDTree(coords(convert)); s.keep=np.ones(nS,bool) if keep is None else keep
    def act(s,pts):
        A=np.zeros((len(pts),nS),bool)
        for i,h in enumerate(s.tree.query_ball_point(np.asarray(pts,float),s.r)): A[i,study[h]]=True
        return A
    def logbf(s,pts,excl=None,return_p=False,CC=None,keep=None):
        """log BF for all 113 concepts at a location (list of points)"""
        CC=C if CC is None else CC
        k=(s.keep if keep is None else keep).copy()
        if excl is not None: k[excl]=False
        A=s.act(pts)[:,k]; T=CC[k]
        n1=T.sum(0); n=k.sum(); n0=n-n1
        a=A.astype(np.float32); h1=a@T.astype(np.float32); h=a.sum(1,keepdims=True); h0=h-h1
        b=h/n
        p1=((h1+s.k0*b)/(n1+s.k0)).mean(0); p0=((h0+s.k0*b)/(n0+s.k0)).mean(0)
        L=np.log(np.maximum(p1,1e-12)/np.maximum(p0,1e-12))
        return (L,p1,p0,b.mean()) if return_p else L
sample=json.load(open(D+'/work/papers.json'))
pmid={x.get('pid'):x.get('pmid') for x in sample}
doi={x.get('pid'):x.get('doi') for x in sample}
drow={d.lower():k for k,d in enumerate(meta.doi) if isinstance(d,str)}
def exrow(pid):
    r=row.get(pmid.get(pid)); 
    if r is None and doi.get(pid): r=drow.get(doi[pid].lower())
    return r
claims=json.load(open(D+'/work/claims_primary.json'))
def auc_matrix(L,cidx,pid,diff_only=False,ok=None):
    """per-claim win probability vs processes claimed in other papers, at own location. L: claims x 113"""
    n=len(cidx); W=np.full(n,np.nan)
    real=L[np.arange(n),cidx]
    for i in range(n):
        m=pid!=pid[i]
        if diff_only: m&=cidx!=cidx[i]
        if ok is not None: m&=ok[i]
        if not m.any(): continue
        v=L[i,cidx[m]]
        W[i]=(v<real[i]-1e-12).mean()+.5*(np.abs(v-real[i])<=1e-12).mean()
    return W
def boot(W,pid,B=5000,seed=1,weight=None):
    rng=np.random.default_rng(seed); u=np.unique(pid); s=np.array([np.nansum(W[pid==p]) for p in u]); c=np.array([np.isfinite(W[pid==p]).sum() for p in u])
    ix=rng.integers(0,len(u),(B,len(u))); b=s[ix].sum(1)/c[ix].sum(1)
    return np.nanpercentile(b,[2.5,97.5])
def boot_full(L,cidx,pid,B=400,seed=1):
    """resample papers for BOTH claims and null pool"""
    rng=np.random.default_rng(seed); u,inv=np.unique(pid,return_inverse=True); n=len(cidx)
    real=L[np.arange(n),cidx]; V=L[:,cidx]; K=(V<real[:,None]-1e-12)+.5*(np.abs(V-real[:,None])<=1e-12); K=K*(pid[:,None]!=pid[None,:]); E=(pid[:,None]!=pid[None,:]).astype(float)
    out=[]
    for _ in range(B):
        w=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))[inv].astype(float)
        d=E@w; g=(d>0)&(w>0); out.append(((K@w)[g]/d[g]*w[g]).sum()/w[g].sum())
    return np.percentile(out,[2.5,97.5])
