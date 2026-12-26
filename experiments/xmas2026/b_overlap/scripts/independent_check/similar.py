from core import *; import itertools, pickle
T=pd.read_csv(N/"selected_targets.csv"); rng=np.random.default_rng(1); out=[]; store={}
def ov(a,b): return len(np.intersect1d(a,b,assume_unique=True))
def fdist(x,y): # min distance mm of each focus of x to y
    return np.sqrt(((x[:,None]-y[None])**2).sum(-1)).min(1)*2
for _,t in T.iterrows():
    P=foci(t.project,t.target); R=[[row(c) for c in p] for p in P]; store[(t.project,t.target)]=P
    num=den=ex=0; idn=0; npair=0; w10=[];w4=[]; pi=[]
    for p,r in zip(P,R):
        for i,j in itertools.combinations(range(len(p)),2):
            o=ov(r[i],r[j]); num+=o; den+=np.sqrt(len(r[i])*len(r[j])); ex+=len(r[i])*len(r[j])/V; npair+=1
            if len(p[i])==len(p[j]) and set(map(tuple,p[i]))==set(map(tuple,p[j])): idn+=1
            d=fdist(p[i],p[j]); w10.append((d<=10).mean()); w4.append((d<=4).mean())
    # between-paper pairs in the same target, contrasts drawn from multi-contrast papers' sizes: use all contrasts
    fl=[(k,c,r) for k,(p,q) in enumerate(zip(P,R)) for c,r in zip(p,q)]
    bn=bd=bx=0;b10=[];b4=[]
    for _ in range(4000):
        a,b=rng.integers(len(fl),size=2)
        if fl[a][0]==fl[b][0]: continue
        ra,rb=fl[a][2],fl[b][2]; bn+=ov(ra,rb); bd+=np.sqrt(len(ra)*len(rb)); bx+=len(ra)*len(rb)/V
        if len(b10)<1500: d=fdist(fl[a][1],fl[b][1]); b10.append((d<=10).mean()); b4.append((d<=4).mean())
    out.append(dict(project=t.project,target=t.target[:25],papers=len(P),contr=len(fl),pairs=npair,identical=idn,Sw=num/den if den else np.nan,Sw_unif=ex/den if den else np.nan,Sb=bn/bd,Sb_unif=bx/bd,w10=np.mean(w10) if w10 else np.nan,b10=np.mean(b10),w4=np.mean(w4) if w4 else np.nan,b4=np.mean(b4)))
d=pd.DataFrame(out); d.to_csv(OUT/"similarity_mine.csv",index=False); pickle.dump(store,open(OUT/"foci.pkl","wb")); print(d.round(3).to_string())
