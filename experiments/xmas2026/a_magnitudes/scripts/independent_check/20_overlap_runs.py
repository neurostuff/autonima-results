import sys,json; sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_a/copy/scripts')
from magpool import *
from scipy.stats import t as tt
E=profiles(); e0=pd.read_csv(B/'tables/estimates_scz.csv')
def run(lab,e,nb=2000,null=False):
    P=Pool(e,B_=nb); T=P.tab; key=list(T[['tissue','region','hemi']].itertuples(index=False,name=None)); y=E.loc[key].scz.values; bp=E.loc[key].bipolar.values; c=compare(P,y,null=null); s=[]
    for q in('sub','cort','all'):
        if q not in c: continue
        m=np.ones(len(T),bool) if q=='all' else (T.tissue==q).values
        # jackknife over groups, fisher z, t
        x=P.x; js=[]
        for g in range(P.G):
            xx=x[x.grp!=g]; 
            if not (x[(x.grp==g)&((x.tissue==q)|(q=='all'))].shape[0]): continue
            b=np.full(len(T),np.nan)
            gb={k:v for k,v in xx.groupby(['tissue','region','hemi'])}
            for i,k in enumerate(key):
                if m[i] and k in gb: z=gb[k]; b[i]=dl(z.g.values,z.v.values,np.ones(len(z)))[0][0]
            js.append(np.arctanh(r_(b[m],y[m])))
        js=np.array(js); N=len(js); se=np.sqrt(((js-js.mean())**2).sum()*(N-1)/N); cr=tt.ppf(.975,N-1); est=np.arctanh(c[q]['r'])
        s.append(f"{q}: n={c[q]['regions']} r={c[q]['r']} boot={c[q]['ci']} jack=[{np.tanh(est-cr*se):.2f},{np.tanh(est+cr*se):.2f}] G={N} bip={r_(T.g.values[m],bp[m]):.2f}"+(f" null95={c[q]['null95']}" if null else ''))
    print(f'## {lab}: papers {P.x.pmcid.nunique()} groups {P.G}'); [print('   ',z) for z in s]; return P
if __name__=='__main__':
    run('reported primary',e0)
    f=e0.copy(); f.loc[f.pmcid=='PMC3413315',['tags','enigma_overlap']]=['WashU-NU',1]
    P=run('PMC3413315 tagged WashU-NU',f)
    run('reported: no ENIGMA sites',e0[e0.enigma_overlap==0])
    n=f[f.enigma_overlap==0]; P=run('no ENIGMA sites, PMC3413315 fixed',n,null=True)
    print(P.x[P.x.tissue=='cort'].groupby(['tags']).agg(p=('pmcid','first'),n=('n_pat','max'),reg=('region','size')))
    S2=['PMC4308444','PMC9996667','PMC7502838','PMC10965930','PMC11943912']; run('+ also UCLA, Yale, KCL/EfCiP, Tokyo Univ (cities in ENIGMA affiliations), unnamed OpenNeuro',n[~n.pmcid.isin(S2)])
    S3=S2+['PMC13701064','PMC9421451','PMC4382088','PMC3875583']; run('+ any paper sharing an author',n[~n.pmcid.isin(S3)])
