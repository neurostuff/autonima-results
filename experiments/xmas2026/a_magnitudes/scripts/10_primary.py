"""PRIMARY RESULT. usage: 10_primary.py <disorder> ; writes tables/primary_<k>.json, tables/regions_<k>.csv"""
import sys, json; from magpool import *
k=sys.argv[1]; name={'scz':'scz','pd':'parkinsons'}[k]; E=profiles(); e=pd.read_csv(B/f'tables/estimates_{k}.csv'); P=Pool(e); y=np.array([E[name].get((t,r,h),np.nan) for t,r,h in P.tab[['tissue','region','hemi']].itertuples(index=False)])
o=dict(papers=int(P.x.pmcid.nunique()),cohort_groups=int(P.G),patients=int(P.x.groupby('pmcid').n_pat.max().sum()),controls=int(P.x.groupby('pmcid').n_ctl.max().sum()),result=compare(P,y)); t=P.tab.assign(enigma=y); t.to_csv(B/f'tables/regions_{k}.csv',index=False); json.dump(o,open(B/f'tables/primary_{k}.json','w'),indent=1); print(json.dumps(o,indent=1))
print(t[t.tissue=='sub'][['region','hemi','k','n_pat','n_ctl','g','lo','hi','tau2','enigma']].round(3).to_string()); c=t[t.tissue=='cort'].sort_values('g'); print(c[['region','hemi','k','n_pat','g','lo','hi','enigma']].round(3).to_string())
