"""Every leak check and sensitivity run, same metric. usage: 11_sensitivity.py <disorder> -> tables/sensitivity_<k>.csv"""
import sys, importlib; from magpool import *
C=importlib.import_module('09_clean'); k=sys.argv[1]; name={'scz':'scz','pd':'parkinsons'}[k]; E=profiles(); d=pd.read_csv(B/f'tables/effects_{k}_filtered.csv'); U=('complete','apriori')
def run(lab,dd,gc='g_f',cl=U,age='primary',ex=True,sel=None,mink=3):
    e=C.combine(dd,gc,cl,age)
    if sel is not None: e=e[sel(e)]
    if len(e)==0: return
    P=Pool(e,ex=ex,mink=mink,B_=1000)
    if len(P.tab)<4: rows.append(dict(run=lab,papers=e.pmcid.nunique(),note='too few regions')); return
    y=np.array([E[name].get((t,r,h),np.nan) for t,r,h in P.tab[['tissue','region','hemi']].itertuples(index=False)]); c=compare(P,y,null=False); o=dict(run=lab,papers=P.x.pmcid.nunique(),cohorts=P.G)
    for q in('sub','cort','all'):
        if q in c: o.update({f'r_{q}':c[q]['r'],f'lo_{q}':c[q]['ci'][0],f'hi_{q}':c[q]['ci'][1],f'n_{q}':c[q]['regions'],f'slope_{q}':c[q]['slope_g_on_d'],f'bias_{q}':c[q]['bias']})
    h=P.tab[(P.tab.region=='hippo')]; o['hippo_g']=round(float(h.g.mean()),3) if len(h) else None; o['k_cort_median']=float(P.tab[P.tab.tissue=='cort'].k.median()) if (P.tab.tissue=='cort').any() else 0; rows.append(o)
rows=[]; run('PRIMARY',d); run('no plausibility filter',d,'g'); run('complete tables only',d,cl=('complete',)); run('a-priori tables only',d,cl=('apriori',)); run('adding significant-only tables',d,cl=('complete','apriori','sigonly')); run('significant-only tables alone',d,cl=('sigonly',),mink=2)
run('signs from printed means only',d[d.sign_source=='means']); run('header confirms patient/control columns',d[(d.sign_source=='means')&(d.header_ok==True)])
run('no cohort de-duplication',d,ex=False); run('age-adjusted large gaps also dropped',d,age='strict')
if k=='scz':
    run('without PMC8896343 (prints ENIGMA values)',d[d.pmcid!='PMC8896343']); run('without tables whose regions were chosen from ENIGMA',d[d.regions_from_enigma==0]); run('without sites that contributed to ENIGMA',d[d.enigma_overlap==0]); run('only sites that contributed to ENIGMA',d[d.enigma_overlap==1])
    run('all three exclusions, signs from means',d[(d.enigma_overlap==0)&(d.regions_from_enigma==0)&(d.pmcid!='PMC8896343')&(d.sign_source=='means')])
rec=['PMC8379533|T3','PMC12032125|MOESM1#p22-24-layout']; run('without rows re-pointed by the analyst',d[~d.id.isin(rec)&~((d.pmcid=='PMC4502575')&(d.region=='put'))&~((d.pmcid=='PMC5226806')&(d.hemi=='R'))])
run('FreeSurfer only',d[d.method=='FreeSurfer']); run('n >= 100 only',d,sel=lambda e:e.n_pat+e.n_ctl>=100); run('n < 100 only',d,sel=lambda e:e.n_pat+e.n_ctl<100)
for lab,rx in (('first-episode / drug-naive / early','FEP|early|naive'),('chronic','^chronic$'),('patient subgroups','subtype|treatment')) if k=='scz' else (('early-stage','^early-stage$'),('subgroups','subtype')): run('stratum: '+lab,d[d.stratum.astype(str).str.contains(rx)])
r=pd.DataFrame(rows); r.to_csv(B/f'tables/sensitivity_{k}.csv',index=False); print(r[['run','papers','cohorts']+[c for c in r if c.startswith(('r_','lo_','hi_','n_','slope_all','bias_'))]+['hippo_g']].to_string())
