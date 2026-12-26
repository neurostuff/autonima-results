import sys; sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_a/copy/scripts')
exec(open('/tmp/claude-0/s/069681506837/scratchpad/verify_a/20_overlap_runs.py').read().split("if __name__")[0])
from scipy import stats
F=pd.read_csv(B/'tables/effects_scz.csv'); x=F[F.pmcid=='PMC12512609']; 
def df_range(t,p):
    ok=[d for d in range(60,500) if abs(2*stats.t.sf(abs(t),d)-p)<=.0005+1e-9]; return (min(ok),max(ok)) if ok else None
R=[(float(t),float(p),df_range(float(t),float(p))) for t,p in zip(x.stat,x.p) if pd.notna(p) and .001<=p<=.3]
los=[r[2][0] for r in R if r[2]]; his=[r[2][1] for r in R if r[2]]; print('pairs',len(R),'unmatched',sum(r[2] is None for r in R),'common df range',max(los) if los else None,min(his) if his else None, 'pairs incompatible with df 304:',sum(1 for r in R if not r[2] or not(r[2][0]<=304<=r[2][1])))
f=e0.copy(); f.loc[f.pmcid=='PMC3413315',['tags','enigma_overlap']]=['WashU-NU',1]
z=f.copy(); m=z.pmcid=='PMC12512609'; k=np.sqrt((1/120+1/113)/(1/160+1/150)); z.loc[m,'g']*=k; z.loc[m,'v']=(1/120+1/113)+z.loc[m,'g']**2/(2*233); z.loc[m,['n_pat','n_ctl']]=[120,113]; run('PMC12512609 rescaled to N=233',z)
run('without PMC12512609 (next Huilongguan paper takes over)',f[f.pmcid!='PMC12512609'])
D=B/'work/enigma/enigmatoolbox/datasets/summary_statistics'
a=pd.read_csv(D/'scz_case-controls_CortThick.csv'); b=pd.read_csv(D/'Schizophrenia_case-controls_CortThick.csv',encoding='latin1'); print(list(a.columns),list(b.columns)); 
c=[q for q in a.columns if q.strip().startswith('d_')][0]; cb=[q for q in b.columns if q.strip().startswith('d_')]; print(c,cb, np.corrcoef(a[c],pd.to_numeric(b[cb[0]],errors='coerce'))[0,1] if cb and len(a)==len(b) else '')
s=pd.read_csv(D/'scz_case-controls_SubVol.csv'); print(s.to_string())
my=pd.read_csv('/tmp/claude-0/s/069681506837/scratchpad/verify_a/my_rows.csv'); th=F
j=my.merge(th[['id','patients','region','hemi','g','row' if 'row' in th else 'cells']].rename(columns={'g':'g_t'}),on=['id','patients','region','hemi'],how='inner',suffixes=('','_t')); j=j[j.g.notna()&j.g_t.notna()]; print('rows matched',len(j),'|diff|>.05:',(abs(j.g-j.g_t)>.05).sum(),'r',round(np.corrcoef(j.g,j.g_t)[0,1],4)); print(j[abs(j.g-j.g_t)>.05].groupby('id').agg(n=('g','size'),mine=('g','median'),theirs=('g_t','median')))
