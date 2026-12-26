"""Schizophrenia only. (1) COCORO, a big raw-data analysis, as a practical ceiling (2) how many cohorts it takes (3) significant-only inflation (4) contrast with the coordinate map (5) specificity and intervals without ENIGMA sites.
-> tables/extras_scz.json, tables/curve_scz.csv, tables/cocoro_scz.csv, tables/mkda_contrast.csv"""
import json, re; from magpool import *; import regions as R, pointers
E=profiles(); e=pd.read_csv(B/'tables/estimates_scz.csv'); P=Pool(e); T=P.tab; key=list(T[['tissue','region','hemi']].itertuples(index=False,name=None)); y=E.loc[key].scz.values; tis=T.tissue.values; O={}; D_=lambda v:v.item() if hasattr(v,'item') else str(v)
parts=dict(sub=tis=='sub',cort=tis=='cort',all=np.ones(len(T),bool))
# (1) COCORO
C={m['pmcid']:m for m in json.load(open(B/'work/cand_scz.json')) if m['pmcid'] in('PMC10914601','PMC5030462')}; co={}
AL={'lhippo':'hippo','rhippo':'hippo','lamyg':'amyg','ramyg':'amyg','lthal':'thal','rthal':'thal','laccumb':'accumb','raccumb':'accumb','lcaud':'caud','rcaud':'caud','lput':'put','rput':'put','lpal':'pal','rpal':'pal'}
t=[t for t in C['PMC5030462']['tables'] if t['tid'].endswith('x1.conv.docx#6')][0]
for r in t['grid'][1:]:
    a=r[0].strip().lower()
    if a in AL: co[('sub',AL[a],a[0].upper())]=pointers.nums(r[3])[0]
t=[t for t in C['PMC10914601']['tables'] if t['tid'].endswith('MOESM2_ESM.pdf#p9')][0]; bad=[]
for r in t['grid'][2:]:
    s,h=R.norm(r[0]); 
    if s and h in('L','R'): co[('cort',s,h)]=pointers.nums(r[1])[0]
    else: bad.append(r[0])
z=np.array([co.get(k,np.nan) for k in key]); pd.DataFrame([dict(tissue=a,region=b,hemi=c,d_cocoro=v) for (a,b,c),v in co.items()]).to_csv(B/'tables/cocoro_scz.csv',index=False)
O['cocoro']=dict(regions_read=len(co),unmatched=bad,**{q:dict(n=int(np.isfinite(z[m]).sum()),r_cocoro_enigma_scz=round(r_(z[m],y[m]),3),r_cocoro_enigma_bipolar=round(r_(z[m],E.loc[key].bipolar.values[m]),3),r_enigma_scz_enigma_bipolar=round(r_(y[m],E.loc[key].bipolar.values[m]),3),r_literature_cocoro=round(r_(T.g.values[m],z[m]),3),r_literature_enigma=round(r_(T.g.values[m],y[m]),3)) for q,m in parts.items()})
# (2) cohorts needed: random subsets of cohort groups, regions with at least one cohort
rng=np.random.default_rng(3); x=P.x; Z={k:x[(x.tissue==k[0])&(x.region==k[1])&(x.hemi==k[2])] for k in key}; Z={k:(h.g.values,h.v.values,h.grp.values) for k,h in Z.items()}; rows=[]
for q in('sub','cort'):
    m=parts[q]; ks=[k for k in key if k[0]==q]; pool=np.unique(np.concatenate([Z[k][2] for k in ks])); full=[g for g in pool if sum(g in Z[k][2] for k in ks)>=.9*len(ks)]
    for lab,G in((q+' (any cohort)',pool),(q+' (cohorts printing nearly all regions)',np.array(full))):
        for n in [1,2,3,4,5,6,8,10,15,20,30,40,50]:
            if n>=len(G): continue
            rr=[]
            for _ in range(200):
                s=np.zeros(P.G); s[rng.choice(G,n,False)]=1; b=np.array([dl(*Z[k][:2],s[Z[k][2]])[0][0] if s[Z[k][2]].any() else np.nan for k in ks]); rr.append(r_(b,y[m]) if np.isfinite(b).sum()>=5 else np.nan)
            rr=np.array(rr); rr=rr[np.isfinite(rr)]
            if len(rr)>50: rows.append(dict(set=lab,cohorts=n,available=len(G),median_r=round(np.median(rr),3),p10=round(np.percentile(rr,10),3),p90=round(np.percentile(rr,90),3)))
pd.DataFrame(rows).to_csv(B/'tables/curve_scz.csv',index=False)
# (3) inflation of significant-only tables: same region, against the unselected pool
a=pd.read_csv(B/'tables/estimates_scz_all.csv'); a=expand(a); s=a[a.selection=='sigonly'].copy(); ref=T.set_index(['tissue','region','hemi']).g; s['ref']=[ref.get((t,r,h),np.nan) for t,r,h in s[['tissue','region','hemi']].itertuples(index=False)]; s=s.dropna(subset=['ref']); s['extra']=s.g.abs()*np.sign(s.g*s.ref)-s.ref.abs()
bp=s.groupby('pmcid').agg(g=('g','mean'),ref=('ref','mean')); bb=np.random.default_rng(4).integers(0,len(bp),(4000,len(bp))); O['significant_only']=dict(papers=len(bp),mean_g=round(bp.g.mean(),3),mean_g_same_regions_unselected=round(bp.ref.mean(),3),difference=round((bp.g-bp.ref).mean(),3),difference_ci=ci((bp.g-bp.ref).values[bb].mean(1)),ratio=round(bp.g.mean()/bp.ref.mean(),2))
for cl in('complete','apriori'):
    w=a[a.selection==cl]; q=Pool(pd.read_csv(B/'tables/estimates_scz.csv').query('selection==@cl'),B_=10).tab; h=q[q.region=='hippo']; O.setdefault('hippocampus_by_table_type',{})[cl]=dict(g_L=round(h[h.hemi=='L'].g.iloc[0],3),g_R=round(h[h.hemi=='R'].g.iloc[0],3),k=int(h.k.max()))
# (4) coordinate map: % of region significant in the 115-study MKDA (experiments/README.md, 'Validation against ENIGMA')
M=[('insula','R',52.7),('insula','L',46.6),('parsopercularis','R',32.4),('lateralorbitofrontal','L',17.0),('superiortemporal','L',.8),('fusiform','R',0),('fusiform','L',0),('inferiortemporal','L',0),('inferiortemporal','R',0),('middletemporal','L',0),('superiortemporal','R',0),('superiorfrontal','L',0)]; S=[('accumb',63.6),('thal',25.9),('amyg',11.2),('caud',7.4),('put',3.6),('hippo',0)]
G=T.set_index(['region','hemi']); Y=pd.Series(y,index=G.index); rows=[]
for r,h,p in M: rows.append(dict(tissue='cort',region=r,hemi=h,mkda_pct=p,g=G.g[(r,h)],lo=G.lo[(r,h)],hi=G.hi[(r,h)],k=G.k[(r,h)],enigma=Y[(r,h)]))
for r,p in S: rows.append(dict(tissue='sub',region=r,hemi='LR mean',mkda_pct=p,g=G.g[r].mean(),lo=G.lo[r].mean(),hi=G.hi[r].mean(),k=G.k[r].max(),enigma=Y[r].mean()))
K=pd.DataFrame(rows); K['detected']=K.hi<0; ra=T.assign(rank=T.groupby('tissue').g.rank().astype(int)).set_index(['region','hemi'])['rank']; K['rank_most_reduced']=[ra[(r.region,r.hemi)] if r.hemi!='LR mean' else np.nan for r in K.itertuples()]; K.to_csv(B/'tables/mkda_contrast.csv',index=False); from scipy.stats import spearmanr
sm=T[T.tissue=='sub'].groupby('region').g.mean().rank().astype(int).to_dict(); O['mkda']=dict(cortical=dict(n=12,rho_mkda_vs_minus_d=round(spearmanr(K.mkda_pct[:12],-K.enigma[:12])[0],2),rho_g_vs_d=round(spearmanr(K.g[:12],K.enigma[:12])[0],2)),subcortical=dict(n=6,rho_mkda_vs_minus_d=round(spearmanr(K.mkda_pct[12:],-K.enigma[12:])[0],2),rho_g_vs_d=round(spearmanr(K.g[12:],K.enigma[12:])[0],2)),missed_by_mkda=int((K.mkda_pct<2).sum()),of_those_detected_by_magnitudes=int(((K.mkda_pct<2)&K.detected).sum()),subcortical_rank_most_reduced=sm,cortical_rank_of_68={f'{r}_{h}':int(ra[(r,h)]) for r in('fusiform','inferiortemporal','middletemporal') for h in 'LR'})
# (5) nothing from sites named in the ENIGMA papers
n=Pool(e[e.enigma_overlap==0]); yk=list(n.tab[['tissue','region','hemi']].itertuples(index=False,name=None)); X=E.loc[yk]; ONE=['22q11','adhd','epilepsy_all','anorexia','antisocial','asd','bipolar','mdd','ocd','parkinsons']; X=X.assign(generic=X[ONE].mean(axis=1)); O['without_enigma_sites']={}
O['without_enigma_sites']['summary']=dict(papers=int(n.x.pmcid.nunique()),cohort_groups=int(n.G),patients=int(n.x.groupby('pmcid').n_pat.max().sum()),cortical_cohorts=int(n.x[n.x.tissue=='cort'].grp.nunique())); cmpn=compare(n,X.scz.values)
Zn={k:(h.g.values,h.v.values,h.grp.values) for k,h in ((k,n.x[(n.x.tissue==k[0])&(n.x.region==k[1])&(n.x.hemi==k[2])]) for k in yk)}
from scipy.stats import t as tt
def jack(Zz,ks,G,yy,m):
    est=r_(np.array([dl(a,v,np.ones(len(a)))[0][0] for a,v,_ in (Zz[k] for k in ks)])[m],yy[m]); js=[]
    for i in range(G):
        if not any((Zz[k][2]==i).any() for k,mm in zip(ks,m) if mm): continue
        b=np.array([dl(a[g!=i],v[g!=i],np.ones((g!=i).sum()))[0][0] if (g!=i).any() else np.nan for a,v,g in (Zz[k] for k in ks)]); js.append(np.arctanh(r_(b[m],yy[m])))
    js=np.array(js); N=len(js); se=np.sqrt(((js-js.mean())**2).sum()*(N-1)/N); c=tt.ppf(.975,N-1); return dict(r=round(est,3),jackknife_t=[round(float(np.tanh(np.arctanh(est)+s*c*se)),3) for s in(-1,1)],cohort_groups=N,lowest_leave_one_out=round(float(np.tanh(js.min())),3))
O['jackknife_primary']={q:jack(Z,key,P.G,y,m) for q,m in parts.items()}
tn=n.tab.tissue.values
for q,m in dict(sub=tn=='sub',cort=tn=='cort',all=np.ones(len(tn),bool)).items():
    r={d:round(r_(n.tab.g.values[m],X[d].values[m]),3) for d in ['scz']+ONE+['generic']}; b1=rboot(n.boot[:,m],X.scz.values[m]); O['without_enigma_sites'][q]=dict(cmpn[q],jackknife=jack(Zn,yk,n.G,X.scz.values,m),rank_of_11=1+sum(r[d]>r['scz'] for d in ONE),r_bipolar=r['bipolar'],r_generic=r['generic'],diff_vs_bipolar_ci=ci(b1-rboot(n.boot[:,m],X.bipolar.values[m])),diff_vs_generic_ci=ci(b1-rboot(n.boot[:,m],X.generic.values[m])))
json.dump(O,open(B/'tables/extras_scz.json','w'),indent=1,default=D_); print(json.dumps(O,indent=1,default=D_)); print(pd.read_csv(B/'tables/curve_scz.csv').to_string()); print(K.round(2).to_string())
