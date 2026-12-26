# wild-bootstrap simulation: known population map theta with corr(theta, ENIGMA)=rho; which interval covers rho?
import sys; sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_a/copy/scripts')
from magpool import *
from scipy.stats import t as tt
E=profiles(); e=pd.read_csv(B/'tables/estimates_scz.csv'); P=Pool(e,B_=10); part=sys.argv[1]; T=P.tab if part=='all' else P.tab[P.tab.tissue==part]; T=T.reset_index(drop=True)
key=list(T[['tissue','region','hemi']].itertuples(index=False,name=None)); y=E.loc[key].scz.values; x=P.x; D=[]
for i,k in enumerate(key):
    z=x[(x.tissue==k[0])&(x.region==k[1])&(x.hemi==k[2])]; D.append((z.g.values-T.g[i],z.v.values,z.grp.values,len(z)))
grp=np.unique(np.concatenate([d[2] for d in D])); rng=np.random.default_rng(int(sys.argv[2])); NS=int(sys.argv[3]); lev=T.g.values
def fit(G,C): return np.array([dl(G[i],D[i][1],C[:,D[i][2]])[0] for i in range(len(key))]).T
for rho in(.7,.8,.9):
    res=[]
    for s in range(NS):
        # theta: right correlation with y, sd of the observed literature map shrunk; L and R of a region share the noise
        sd=np.std(lev)*.85; nz=pd.Series(rng.normal(size=len(key))); nz=nz.groupby([k[1] for k in key]).transform('first').values+.4*rng.normal(size=len(key)); ys=(y-y.mean())/y.std(); nz=nz-nz.mean()-ys*np.mean((nz-nz.mean())*ys); nz/=nz.std(); th=lev.mean()+sd*(rho*ys+np.sqrt(1-rho**2)*nz)
        sg=np.zeros(P.G); sg[grp]=rng.choice([-1,1],len(grp)); G=[th[i]+sg[D[i][2]]*D[i][0]*np.sqrt(D[i][3]/(D[i][3]-1)) for i in range(len(key))]
        one=fit(G,np.ones((1,P.G)))[0]; r=r_(one,y); C=rng.multinomial(P.G,np.ones(P.G)/P.G,size=300); bt=fit(G,C); has=np.array([C[:,D[i][2]].sum(1)>0 for i in range(len(key))]).T; bt=np.where(has,bt,np.nan); br=rboot(bt,y); lo,hi=np.nanpercentile(br,[2.5,97.5])
        JC=1-np.eye(P.G)[grp]; jt=fit(G,JC); hj=np.array([JC[:,D[i][2]].sum(1)>0 for i in range(len(key))]).T; jz=np.arctanh(rboot(np.where(hj,jt,np.nan),y)); N=len(grp); se=np.sqrt(((jz-jz.mean())**2).sum()*(N-1)/N); c=tt.ppf(.975,N-1); jl,jh=np.tanh(np.arctanh(r)-c*se),np.tanh(np.arctanh(r)+c*se)
        res.append((r,np.nanmedian(br),lo<=rho<=hi,rho>hi,rho<lo,jl<=rho<=jh,rho>jh,rho<jl))
    m=np.array(res,float).mean(0); print(part,'true',rho,'mean estimate %.3f mean boot median %.3f | percentile covers %.2f (true above %.2f, below %.2f) | jackknife covers %.2f (above %.2f, below %.2f)'%tuple(m),flush=True)
