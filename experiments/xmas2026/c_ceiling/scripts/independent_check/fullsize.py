"""Extrapolation test at the REAL sizes: use each project's whole pipeline library (hundreds of papers) as the literature.
First team = nE random papers, second = k of them + a others. theta from the first team's halves only (their estimator), C vs direct r2."""
import sys, zlib, csv, numpy as np, pandas as pd
from blind import *
def one(x):
    p,t,nE,nP,k,part=x; a=nP-k
    ip,PM=rows(W/f"run_{p}__{cat[p]['canonical']['best']}.npz"); o=R/f"projects/{p}/{cat[p]['canonical']['best']}/outputs"
    ss=L(o/'nimads_studyset.json'); an=L(o/'nimads_annotation.json'); an=an[0] if isinstance(an,list) else an
    if part=='column':
        P=papers(ss,an,L(R/f'projects/{p}/nmb_mappings.json')['annotation_mappings'][t],ip)
    else:
        a2s={str(q['id']):str(s['id']) for s in ss['studies'] for q in s['analyses']}; P={}
        cols=set(L(R/f'projects/{p}/nmb_mappings.json')['annotation_mappings'].values())
        for n in an['notes']:
            i=str(n['analysis'])
            if i in ip and any(n['note'].get(c) is True for c in cols): P.setdefault(a2s[i],set()).add(ip[i])
    ks=list(P); N_=len(ks); need=nE+a; f=min(1.,N_/need); n1,k1=round(f*nE),round(f*k); a1=min(round(f*a),N_-n1)
    if n1<100 and part=='column' or n1<6: return None
    rng=np.random.default_rng(zlib.crc32((p+t+part).encode())); r=[]
    for _ in range(24):
        q=rng.permutation(N_); A=q[:n1]; B=np.r_[A[:k1],q[n1:n1+a1]]; zz=lambda I:zmap(PM,[i for j in I for i in P[ks[j]]])
        d=cc(zz(A),zz(B)); h=n1//2; s=[]
        for _ in range(12):
            u=rng.permutation(A); s.append(cc(zz(u[:h]),zz(u[h:])))
        th=inv(np.mean(s),h,n1-h,0); r.append((d,d*d,mod(th,n1,k1+a1,k1)**2,th))
    r=np.array(r); return dict(project=p,target=t,pool=part,N=N_,scale=round(f,2),n1=n1,n2=k1+a1,k=k1,theta=r[:,3].mean(),direct=r[:,1].mean(),direct_rmean2=r[:,0].mean()**2,model=r[:,2].mean(),se=(r[:,1]-r[:,2]).std()/24**.5)
if __name__=='__main__':
    from multiprocessing import Pool
    d=pd.read_csv('/home/user/autonima-results/experiments/xmas2026/c_ceiling/tables/ceiling.csv')
    J=[(r.project,r.target,r.n_expert,r.n_pipeline,r.shared,'project') for r in d.itertuples()]
    with Pool(4) as q: out=[x for x in q.imap_unordered(one,J) if x]
    D=pd.DataFrame(out); D.to_csv('fullsize.csv',index=False); D['err']=D.model-D.direct; print(D.round(3).to_string())
    for lab,m in (('all',D.n1>0),('n1>=80',D.n1>=80),('n1>=100',D.n1>=100),('n1<80',D.n1<80)): x=D[m]; print(lab,len(x),'direct %.3f model %.3f ratio %.3f mae %.3f'%(x.direct.mean(),x.model.mean(),x.direct.mean()/x.model.mean(),x.err.abs().mean()))
