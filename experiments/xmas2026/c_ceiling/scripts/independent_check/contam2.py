"""Contamination curve at the pipeline's REAL sizes. Literature = project pipeline pool (as fullsize.py); off-topic papers = other projects' expert papers
(random mix, as in 04) or one single other target (as C_foreign_lower). Also the same pools at 04's scaled-down sizes."""
from fullsize import *
def gpool_old():
    d=pd.read_csv('/home/user/autonima-results/experiments/xmas2026/c_ceiling/tables/ceiling.csv'); G={}
    for p in d.project.unique():
        g=N/f'data/nimads/{p}/merged'; ei,EM=rows(W/f'gold_{p}.npz'); ss,an=L(g/'nimads_studyset.json'),L(g/'nimads_annotation.json'); u={}; S={}
        for t in d[d.project==p].target:
            q=papers(ss,an,t,ei); S[t]=q
            for a,b in q.items(): u.setdefault(a,set()).update(b)
        G[p]=(EM,{a:sorted(b) for a,b in u.items()},S)
    return G
def gpool():
    d=pd.read_csv('/home/user/autonima-results/experiments/xmas2026/c_ceiling/tables/ceiling.csv'); G={}
    for p in d.project.unique():
        run=cat[p]['canonical']['best']; o=R/f'projects/{p}/{run}/outputs'; ei,EM=rows(W/f'run_{p}__{run}.npz'); ss,an=L(o/'nimads_studyset.json'),L(o/'nimads_annotation.json'); u={}; S={}
        mp=L(R/f'projects/{p}/nmb_mappings.json')['annotation_mappings']
        for t in d[d.project==p].target:
            q=papers(ss,an,mp[t],ei)
            if len(q)>=20: S[t]=q
            for a,b in q.items(): u.setdefault(a,set()).update(b)
        if S: G[p]=(EM,{a:sorted(b) for a,b in u.items()},S)
    return G
def zm(ms):
    m=sp.vstack(ms).tocsr() if len(ms)>1 else ms[0]; return zmap(m,np.arange(m.shape[0]))
def one(x):
    p,t,nE,nP,k,scale=x; a=nP-k; global GG
    if 'GG' not in globals(): GG=gpool()
    ip,PM=rows(W/f"run_{p}__{cat[p]['canonical']['best']}.npz"); o=R/f"projects/{p}/{cat[p]['canonical']['best']}/outputs"
    ss=L(o/'nimads_studyset.json'); an=L(o/'nimads_annotation.json'); an=an[0] if isinstance(an,list) else an
    a2s={str(q['id']):str(s['id']) for s in ss['studies'] for q in s['analyses']}; P={}; cols=set(L(R/f'projects/{p}/nmb_mappings.json')['annotation_mappings'].values())
    for n in an['notes']:
        i=str(n['analysis'])
        if i in ip and any(n['note'].get(c) is True for c in cols): P.setdefault(a2s[i],set()).add(ip[i])
    ks=list(P); N_=len(ks); f=min(1.,N_/(nE+a))
    if scale: f=min(f,nE/(nE+a))
    n1,k1=round(f*nE),round(f*k); a1=min(round(f*a),N_-n1)
    if a1<4 or n1<6: return None
    rng=np.random.default_rng(zlib.crc32((p+t).encode())); oth=[q for q in GG if q!=p]; res=[]
    for _ in range(12):
        q=rng.permutation(N_); A=q[:n1]; fr=q[n1:n1+a1]; tk=lambda I:PM[[i for j in I for i in P[ks[j]]]]; zA=zm([tk(A)]); row=[]
        for c in (0,.25,.5,.75,1): 
            nc=round(c*a1); ms=[tk(np.r_[A[:k1],fr[:a1-nc]].astype(int))]
            for q2 in rng.choice(oth,nc): EM,u,_=GG[q2]; kk=list(u); ms.append(EM[u[kk[rng.integers(len(kk))]]])
            row.append(cc(zA,zm(ms))**2)
        q2=oth[rng.integers(len(oth))]; EM,u,S=GG[q2]; s_=S[list(S)[rng.integers(len(S))]]; kk=list(s_)
        for c in (.25,.5,.75,1):
            nc=round(c*a1); row.append(cc(zA,zm([tk(np.r_[A[:k1],fr[:a1-nc]].astype(int))]+[EM[s_[kk[i]]] for i in rng.integers(len(kk),size=nc)]))**2)
        res.append(row)
    return dict(project=p,target=t,scaled=scale,n1=n1,k1=k1,a1=a1,**dict(zip(('c0','c25','c50','c75','c100','t25','t50','t75','t100'),np.mean(res,0))))
if __name__=='__main__':
    from multiprocessing import Pool
    d=pd.read_csv('/home/user/autonima-results/experiments/xmas2026/c_ceiling/tables/ceiling.csv')
    J=[(r.project,r.target,r.n_expert,r.n_pipeline,r.shared,s) for r in d.itertuples() for s in (0,1) if r.project!='vbm_of_ptsd']
    with Pool(4) as q: D=pd.DataFrame([x for x in q.imap_unordered(one,J) if x])
    D.to_csv('contam2.csv',index=False); v=['c0','c25','c50','c75','c100','t25','t50','t75','t100']
    for s,g in D.groupby('scaled'):
        m=g[v].mean(); rel=m/m.c0; print('scaled' if s else 'real size',len(g),rel.round(3).to_dict(),'share at .866: %.2f, .76: %.2f .957: %.2f'%tuple(np.interp(-w,-rel[v[:5]].values,[0,.25,.5,.75,1]) for w in (.866,.76,.957)),' one topic: %.2f %.2f %.2f'%tuple(np.interp(-w,-np.r_[1,rel[v[5:]].values],[0,.25,.5,.75,1]) for w in (.866,.76,.957)))
