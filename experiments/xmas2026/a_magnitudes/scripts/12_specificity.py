"""Pre-registered specificity test + honest intervals + spin null. usage: 12_specificity.py <disorder> -> tables/specificity_<k>.csv, tables/specificity_<k>.json, tables/intervals_<k>.json"""
import sys, json; from magpool import *; from scipy.stats import norm
from scipy.optimize import linear_sum_assignment
k=sys.argv[1]; me={'scz':'scz','pd':'parkinsons'}[k]; E=profiles(); e=pd.read_csv(B/f'tables/estimates_{k}.csv'); P=Pool(e); key=list(P.tab[['tissue','region','hemi']].itertuples(index=False,name=None)); X=E.loc[key]
ONE=['scz','22q11','adhd','epilepsy_all','anorexia','antisocial','asd','bipolar','mdd','ocd','parkinsons']       # one profile per disorder
oth=[d for d in ONE if d!=me]; X=X.assign(generic=X[oth].mean(axis=1)); g=P.tab.g.values; tis=P.tab.tissue.values; rows=[]; J={}
def partial(a,b,c):
    R=lambda y,z:y-np.polyval(np.polyfit(z,y,1),z); return np.corrcoef(R(a,c),R(b,c))[0,1]
for q in('sub','cort','all'):
    m=np.ones(len(g),bool) if q=='all' else tis==q
    if m.sum()<4: continue
    r={d:r_(g[m],X[d].values[m]) for d in E.columns.tolist()+['generic']}; rb={d:rboot(P.boot[:,m],X[d].values[m]) for d in r}
    for d in r: rows.append(dict(part=q,profile=d,one_per_disorder=int(d in ONE),r=round(r[d],3),lo=ci(rb[d])[0],hi=ci(rb[d])[1],r_with_true_enigma_profile=round(r_(X[me].values[m],X[d].values[m]),3)))
    rk=1+sum(r[d]>r[me] for d in oth); RB=np.array([rb[d] for d in oth]); rkb=1+(RB>rb[me]).sum(0); best=max(oth,key=lambda d:r[d]); y=X[me].values[m]; G=X.generic.values[m]
    ok=np.isfinite(P.boot[:,m]).all(1); pb=np.array([(partial(b,y,G),partial(b,G,y)) for b in P.boot[ok][:,m][:1000]])
    J[q]=dict(regions=int(m.sum()),r_true=round(r[me],3),rank_of_11=rk,rank_of_14=1+sum(r[d]>r[me] for d in E.columns if d!=me),boot_share_rank1=round(float((rkb==1).mean()),3),boot_share_rank_1to3=round(float((rkb<=3).mean()),3),best_other=best,r_best_other=round(r[best],3),diff_vs_best_other=round(r[me]-r[best],3),diff_vs_best_other_ci=ci(rb[me]-rb[best]),r_generic=round(r['generic'],3),diff_vs_generic=round(r[me]-r['generic'],3),diff_vs_generic_ci=ci(rb[me]-rb['generic']),boot_share_true_beats_generic=round(float((rb[me]>rb['generic']).mean()),3),
        partial_true_given_generic=round(partial(g[m],y,G),3),partial_true_given_generic_ci=ci(pb[:,0]),partial_generic_given_true=round(partial(g[m],G,y),3),partial_generic_given_true_ci=ci(pb[:,1]),r_enigma_true_vs_generic=round(r_(y,G),3))
pd.DataFrame(rows).sort_values(['part','r'],ascending=[True,False]).to_csv(B/f'tables/specificity_{k}.csv',index=False)
# ---- intervals: percentile vs BCa vs jackknife over cohort groups
I={}; x=P.x
def rall(drop=None):
    o=[]
    for (t,r,h) in key:
        z=x[(x.tissue==t)&(x.region==r)&(x.hemi==h)]; z=z[z.grp!=drop] if drop is not None else z; o.append(dl(z.g.values,z.v.values,np.ones(len(z)))[0][0] if len(z) else np.nan)
    return np.array(o)
Z=x.set_index(['tissue','region','hemi']).sort_index(); C={kk:(Z.loc[[kk]].g.values,Z.loc[[kk]].v.values,Z.loc[[kk]].grp.values) for kk in key}
def fast(drop):
    o=[]
    for kk in key:
        a,v,gr=C[kk]; s=gr!=drop; o.append(dl(a[s],v[s],np.ones(s.sum()))[0][0] if s.any() else np.nan)
    return np.array(o)
JK=np.array([fast(i) for i in range(P.G)])
for q in('sub','cort','all'):
    m=np.ones(len(g),bool) if q=='all' else tis==q
    if m.sum()<4: continue
    y=X[me].values[m]; est=r_(g[m],y); b=rboot(P.boot[:,m],y); b=b[np.isfinite(b)]; j=rboot(JK[:,m],y); inv=np.arange(P.G); use=[i for i in inv if (x[(x.grp==i)&((x.tissue==q)|(q=='all'))].shape[0]>0)]; jz=np.arctanh(j[use]); n=len(use); th=n*np.arctanh(est)-(n-1)*jz; se=np.sqrt(((jz-jz.mean())**2).sum()*(n-1)/n)
    z0=norm.ppf((b<est).mean()); aa=((jz.mean()-jz)**3).sum()/(6*((jz.mean()-jz)**2).sum()**1.5); f=lambda p:norm.cdf(z0+(z0+norm.ppf(p))/(1-aa*(z0+norm.ppf(p))))
    I[q]=dict(r=round(est,3),percentile=ci(b),boot_median=round(float(np.median(b)),3),share_of_boot_below_estimate=round(float((b<est).mean()),3),bca=[round(float(np.percentile(b,100*f(p))),3) for p in(.025,.975)],jackknife_fisher_z=[round(float(np.tanh(np.arctanh(est)+s*1.96*se)),3) for s in(-1,1)],cohort_groups=n,largest_single_drop=round(float(np.nanmin(j[use])),3))
# ---- spin null on the cortical sphere
if (tis=='cort').sum()>=20:
    sph={}; lab=pd.read_csv(B/'work/enigma/enigmatoolbox/datasets/parcellations/aparc_fsa5.csv',header=None).values.ravel().astype(int)
    import base64, zlib, re
    def gii(f):
        s=open(f).read(); da=re.findall(r'<DataArray(.*?)>(.*?)</DataArray>',s,re.S)[0]; dt=re.search(r'<Data>(.*?)</Data>',da[1],re.S).group(1); n=int(re.search(r'Dim0="(\d+)"',da[0]).group(1)); raw=base64.b64decode(dt.strip()); raw=zlib.decompress(raw) if 'GZip' in da[0] else raw; return np.frombuffer(raw,dtype='<f4').reshape(n,3)
    S=B/'work/enigma/enigmatoolbox/datasets/surfaces'; L,R=gii(S/'fsa5_sphere_lh.gii'),gii(S/'fsa5_sphere_rh.gii'); nv=len(L)
    NAMES='bankssts caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform inferiorparietal inferiortemporal isthmuscingulate lateraloccipital lateralorbitofrontal lingual medialorbitofrontal middletemporal parahippocampal paracentral parsopercularis parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal superiortemporal supramarginal frontalpole temporalpole transversetemporal insula'.split()
    ul=[u for u in np.unique(lab[:nv]) if u>0]; ur=[u for u in np.unique(lab[nv:]) if u>0]; print('labels',len(ul),len(ur),ul[:3],ul[-2:],ur[:3],ur[-2:])
    I['spin_labels']=[len(ul),len(ur)]; cen={}
    for h,V,l,u in(('L',L,lab[:nv],ul),('R',R,lab[nv:],ur)):
        q0=[z for z in u if not(len(u)==35 and z in(4,39))] if len(u)==35 else u      # drop corpus callosum if coded
        assert len(q0)==34,(h,u); 
        for nm,z in zip(NAMES,q0): c=V[l==z].mean(0); cen[(nm,h)]=c/np.linalg.norm(c)
    rng=np.random.default_rng(5); m=tis=='cort'; ky=[(r,h) for t,r,h in key if t=='cort']; gc=g[m]; yc=X[me].values[m]; out=[]; hv=np.array([h for _,h in ky])
    for _ in range(2000):
        Q,Rr=np.linalg.qr(rng.normal(size=(3,3))); Q=Q*np.sign(np.diag(Rr)); Q=Q if np.linalg.det(Q)>0 else -Q; F=np.diag([-1,1,1]); yy=np.empty(len(ky))
        for h,O in(('L',Q),('R',F@Q@F)):
            ix=np.where(hv==h)[0]; A=np.array([cen[ky[i]] for i in ix]); D=((A[:,None]-(A@O.T)[None])**2).sum(2); a,c=linear_sum_assignment(D); yy[ix[a]]=yc[ix[c]]
        out.append(r_(gc,yy))
    out=np.array(out); est=r_(gc,yc); I['spin_cortex']=dict(r=round(est,3),null95=round(float(np.percentile(out,95)),3),p=round(float((1+(out>=est).sum())/(1+len(out))),4)); I['centroid_check']={n:[round(float(v),2) for v in cen[(n,'L')]] for n in('frontalpole','lateraloccipital','temporalpole','superiorparietal')}
D_=lambda v:v.item() if hasattr(v,'item') else str(v)
json.dump(J,open(B/f'tables/specificity_{k}.json','w'),indent=1,default=D_); json.dump(I,open(B/f'tables/intervals_{k}.json','w'),indent=1,default=D_); print(json.dumps(J,indent=1,default=D_)); print(json.dumps(I,default=D_)); print(pd.DataFrame(rows).pivot_table(index='profile',columns='part',values='r').sort_values('all',ascending=False))
