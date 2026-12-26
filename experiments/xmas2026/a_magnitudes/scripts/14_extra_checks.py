"""Small checks an opponent would ask for. -> tables/extra_checks.json"""
import json; from magpool import *
E=profiles(); O={}; D_=lambda v:v.item() if hasattr(v,'item') else str(v)
for k,nm in(('scz','scz'),('pd','parkinsons')):
    e=pd.read_csv(B/f'tables/estimates_{k}.csv'); P=Pool(e); T=P.tab; key=list(T[['tissue','region','hemi']].itertuples(index=False,name=None)); y=E.loc[key][nm].values; o={}
    for q in('sub','cort'):
        m=(T.tissue==q).values
        if m.sum()<4: continue
        g=T.g.values[m]; d=y[m]; b=P.boot[:,m]
        o[q]=dict(mae=round(np.abs(g-d).mean(),3),mae_predict_zero=round(np.abs(d).mean(),3),mae_predict_one_number_enigma_mean=round(np.abs(d-d.mean()).mean(),3),mean_error=round((g-d).mean(),3),mean_error_ci=ci(np.nanmean(b-d,axis=1)),share_abs_g_under_0p2=round((np.abs(g)<.2).mean(),3),regions_with_interval_below_zero=int((T.hi.values[m]<0).sum()),regions=int(m.sum()),median_cohorts_per_region=float(T.k[m].median()),enigma_inside_interval=int(((T.lo.values[m]<=d)&(d<=T.hi.values[m])).sum()))
        # is the level (mean) or the shape recovered? share of regions whose sign agrees
        o[q]['sign_agreement']=round((np.sign(g)==np.sign(d)).mean(),3)
    a=expand(pd.read_csv(B/f'tables/estimates_{k}_all.csv')); s=a[a.selection=='sigonly'].copy(); ref=T.set_index(['tissue','region','hemi']).g; s['ref']=[ref.get((t,r,h),np.nan) for t,r,h in s[['tissue','region','hemi']].itertuples(index=False)]; s=s.dropna(subset=['ref']); bp=s.groupby('pmcid').agg(g=('g','mean'),ref=('ref','mean')); bb=np.random.default_rng(4).integers(0,len(bp),(4000,len(bp))); f=(bp.g.abs()-bp.ref.abs()).values
    o['significant_only_inflation']=dict(papers=len(bp),mean_abs_g=round(bp.g.abs().mean(),3),mean_abs_g_same_regions_unselected=round(bp.ref.abs().mean(),3),difference=round(f.mean(),3),difference_ci=ci(f[bb].mean(1)))
    # one small paper scatters around the pooled value too: same measure for the unselected papers
    un=P.x.copy(); un['ref']=[ref.get((t,r,h),np.nan) for t,r,h in un[['tissue','region','hemi']].itertuples(index=False)]; un=un.dropna(subset=['ref']); q1=un.groupby('pmcid').agg(g=('g',lambda v:v.abs().mean()),ref=('ref',lambda v:v.abs().mean()),n=('n_pat','max')); s1=s.groupby('pmcid').agg(g=('g',lambda v:v.abs().mean()),n=('n_pat','max'))
    o['significant_only_inflation'].update(mean_abs_g_of_single_unselected_papers=round(q1.g.mean(),3),median_patients_sigonly=float(s1.n.median()),median_patients_unselected=float(q1.n.median()))
    F=pd.read_csv(B/f'tables/effects_{k}_filtered.csv'); w=F[F.g.notna()]; o['sign_from_printed_means_share_of_rows']=round((w.sign_source=='means').mean(),3)
    u=P.x.merge(e[['pmcid','region','hemi']],how='left') if 0 else P.x; o['sign_from_printed_means_share_of_pooled_estimates']=round(u.sign_means.mean(),3)
    O[k]=o
c=pd.read_csv(B/'tables/cocoro_scz.csv').set_index(['tissue','region','hemi']).d_cocoro; e=pd.read_csv(B/'tables/estimates_scz.csv'); JP='Osaka Tokyo Keio Toyama Kanazawa Kyushu Kochi Matsuzawa'.split(); d=pd.read_csv(B/'tables/table_decisions_scz.csv'); jp=set(d[d.site.astype(str).str.contains('Osaka|Tokyo|Keio|Toyama|Kanazawa|Kyushu|Kochi|Hokkaido|Kyoto')].id.str.split('|').str[0])
for lab,x in(('all pooled papers',e),('no Japanese sites',e[~e.pmcid.isin(jp)]),('no Japanese and no ENIGMA sites',e[~e.pmcid.isin(jp)&(e.enigma_overlap==0)])):
    P=Pool(x); key=list(P.tab[['tissue','region','hemi']].itertuples(index=False,name=None)); z=np.array([c.get(q,np.nan) for q in key]); O.setdefault('target_cocoro_instead_of_enigma',{})[lab]={q:dict(r=round(r_(P.tab.g.values[m],z[m]),3),ci=ci(rboot(P.boot[:,m],z[m])),n=int(m.sum())) for q,m in(('sub',(P.tab.tissue=='sub').values),('cort',(P.tab.tissue=='cort').values),('all',np.ones(len(P.tab),bool))) if m.sum()>3}; O['target_cocoro_instead_of_enigma'][lab]['papers']=int(P.x.pmcid.nunique())
x=Pool(e).x; O['cortical_cohorts']=x[x.tissue=='cort'].groupby(['grp','tags']).agg(papers=('pmcid',lambda v:' '.join(sorted(set(v)))),n_pat=('n_pat','max'),regions=('region','size'),enigma_site=('enigma_overlap','max'),mean_g=('g',lambda v:round(v.mean(),2))).reset_index().drop(columns='grp').to_dict('records')
json.dump(O,open(B/'tables/extra_checks.json','w'),indent=1,default=D_); print(json.dumps(O,indent=1,default=D_))
