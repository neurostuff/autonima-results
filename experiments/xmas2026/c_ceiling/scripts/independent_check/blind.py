"""Blind ceiling: size-scaled subsampling of the expert set WITH the pipeline's overlap, plus a count-space pair-covariance estimator.
Own code; only the cached binary 10 mm rows are borrowed."""
import json, csv, yaml, sys, zlib
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.stats import norm
from scipy.optimize import brentq
R=Path('/home/user/autonima-results'); N=Path('/home/user/neurometabench'); W=R/'experiments/xmas2026/common/work'
sys.path.insert(0,str(R/'scripts')); from benchmark_exclusions import is_excluded
cat=yaml.safe_load((R/'run_categories.yaml').read_text())['projects']
def L(p): return json.load(open(p))
def rows(npz):
    d=np.load(npz); return dict(zip(map(str,d['ids']),range(len(d['ids'])))), sp.csr_matrix((d['data'],d['indices'],d['indptr']),shape=tuple(d['shape']))
def papers(ss,an,col,idx):
    an=an[0] if isinstance(an,list) else an; a2s={str(a['id']):str(s['id']) for s in ss['studies'] for a in s['analyses']}
    o={}
    for n in an['notes']:
        a=str(n['analysis'])
        if n['note'].get(col) is True and a in idx: o.setdefault(a2s[a],set()).add(idx[a])
    return {k:sorted(v) for k,v in o.items()}
def zmap(M,rr):
    m=M[rr]; c=np.bincount(m.indices,minlength=M.shape[1]); p=np.diff(m.indptr)/M.shape[1]
    # exact null pmf of the count, by FFT-free convolution
    pm=np.ones(1)
    for q in p: pm=np.convolve(pm,(1-q,q))
    sf=np.cumsum(pm[::-1])[::-1].clip(1e-300,1); return norm.isf(sf).clip(0)[c]
def cc(a,b): return float(np.corrcoef(a,b)[0,1])
def mod(t,a,b,k): return (t+k/(a*b))/np.sqrt((t+1/a)*(t+1/b))
def inv(r,a,b,k):
    f=lambda u: mod(np.exp(u),a,b,k)-r
    lo,hi=-20,12
    return float(np.exp(brentq(f,lo,hi))) if f(lo)<0<f(hi) else (0. if r<=mod(1e-9,a,b,k) else 1e5)
def load(p,t):
    g=N/f'data/nimads/{p}/merged'; ei,EM=rows(W/f'gold_{p}.npz'); E=papers(L(g/'nimads_studyset.json'),L(g/'nimads_annotation.json'),t,ei)
    run=cat[p]['canonical']['best']; col=L(R/f'projects/{p}/nmb_mappings.json')['annotation_mappings'][t]; o=R/f'projects/{p}/{run}/outputs'
    pi,PM=rows(W/f'run_{p}__{run}.npz'); P=papers(L(o/'nimads_studyset.json'),L(o/'nimads_annotation.json'),col,pi)
    return E,EM,P,PM
fl=lambda D,ks:[r for k in ks for r in D[k]]
def paircov(E,EM,keys=None):
    """count-space: covariance across voxels of paper count maps; signal=mean off-diagonal, noise=mean diag - signal"""
    ks=keys or list(E); V=EM.shape[1]
    G=sp.csr_matrix((np.ones(sum(len(E[k]) for k in ks)),([i for i,k in enumerate(ks) for _ in E[k]],[r for k in ks for r in E[k]])),shape=(len(ks),EM.shape[0]))
    X=(G@EM).tocsr(); mu=np.asarray(X.mean(1)).ravel(); C=(X@X.T).toarray()/V-np.outer(mu,mu); n=len(ks)
    s=(C.sum()-np.trace(C))/(n*(n-1)); return s/(np.trace(C)/n-s)
def run(p,t,reps=60):
    E,EM,P,PM=load(p,t); ke=list(E); kp=list(P); nE,nP=len(ke),len(kp); sh=[x for x in ke if x in P]; k=len(sh)
    rng=np.random.default_rng(zlib.crc32((p+t).encode())); obs=cc(zmap(EM,fl(E,ke)),zmap(PM,fl(P,kp)))
    smax=nE/(nE+nP-k); th=[]
    for f in (.5,.7,.85,1.):
        s=f*smax; a,b,kk=max(2,round(s*nE)),max(2,round(s*nP)),round(s*k); 
        while a+b-kk>nE: b-=1
        rs=[]
        for _ in range(reps):
            o=rng.permutation(nE); A=o[:a]; B=np.r_[o[:kk],o[a:a+b-kk]]
            rs.append(cc(zmap(EM,fl(E,[ke[i] for i in A])),zmap(EM,fl(E,[ke[i] for i in B]))))
        th.append((f,a,b,kk,float(np.mean(rs)),inv(np.mean(rs),a,b,kk)))
    tc=paircov(E,EM)
    x=np.log([q[0] for q in th]); y=np.log([max(q[5],1e-6) for q in th]); sl=np.polyfit(x,y,1)[0]
    t1=th[-1][5]; Cb=mod(t1,nE,nP,k)**2; Cc=mod(tc,nE,nP,k)**2
    return dict(project=p,target=t,nE=nE,nP=nP,k=k,smax=round(smax,3),obs_r2=obs**2,theta_sub=t1,theta_cov=tc,theta_slope=sl,C_sub=Cb,C_cov=Cc,NP_sub=obs**2/Cb,NP_cov=obs**2/Cc,steps=json.dumps([[round(v,4) for v in q] for q in th]))
def rs(x): return run(*x)
if __name__=='__main__':
    from multiprocessing import Pool
    T=[(r['project'],r['target']) for r in csv.DictReader(open(N/'data/selected_targets.csv')) if r['project']!='dementia' and not is_excluded(r['project'],r['target'])]
    with Pool(3) as q, open('blind.csv','w',newline='') as f:
        w=None
        for d in q.imap_unordered(rs,T):
            if w is None: w=csv.DictWriter(f,d.keys()); w.writeheader()
            w.writerow(d); f.flush(); print({a:(round(b,3) if isinstance(b,float) else b) for a,b in d.items() if a!='steps'},flush=True)
