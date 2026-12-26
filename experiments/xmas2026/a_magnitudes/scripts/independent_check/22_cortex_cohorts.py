import sys,itertools; sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_a/copy/scripts')
from magpool import *
E=profiles(); e=pd.read_csv(B/'tables/estimates_scz.csv'); P=Pool(e); x=P.x[P.x.tissue=='cort'].copy(); T=P.tab[P.tab.tissue=='cort']; key=list(T[['tissue','region','hemi']].itertuples(index=False,name=None)); y=E.loc[key].scz; bp=E.loc[key].bipolar
x['w']=1/(x.v+[T.set_index(['region','hemi']).tau2[(r,h)] for r,h in zip(x.region,x.hemi)]); x['w']/=x.groupby(['region','hemi']).w.transform('sum')
q=x.groupby('grp').agg(tags=('tags',lambda v:','.join(sorted(set(v)))),papers=('pmcid',lambda v:' '.join(sorted(set(v)))),n_pat=('n_pat','max'),n_ctl=('n_ctl','max'),cells=('g','size'),weight=('w',lambda v:round(v.sum()/68,3)),en=('enigma_overlap','max'),mean_g=('g','mean'))
def rr(z,ref=y): s=z.set_index(['tissue','region','hemi']).g; k=[i for i in key if i in s.index]; return round(r_(s.loc[k].values,ref.loc[k].values),2)
q['r_enigma']=[rr(x[x.grp==g]) if (x.grp==g).sum()>4 else None for g in q.index]; q['r_bip']=[rr(x[x.grp==g],bp) if (x.grp==g).sum()>4 else None for g in q.index]
print(q.sort_values('cells',ascending=False).to_string()); print('k distribution',T.k.value_counts().sort_index().to_dict())
def pooled(gs):
    b=[]
    for k in key:
        z=x[(x.region==k[1])&(x.hemi==k[2])&x.grp.isin(gs)]; b.append(dl(z.g.values,z.v.values,np.ones(len(z)))[0][0] if len(z) else np.nan)
    return r_(np.array(b),y.values)
G=list(q.index); full=[g for g in G if q.cells[g]>=60]; print('whole-atlas groups',len(full),'pooled alone r',round(pooled(full),3),'others only',round(pooled([g for g in G if g not in full]),3))
l2=[(round(pooled([g for g in G if g not in c]),3),[q.papers[i][:21] for i in c]) for c in itertools.combinations(G,2)]; l2.sort(); print('leave two out worst',l2[:4])
l1=sorted((round(pooled([g for g in G if g!=c]),3),q.papers[c][:30]) for c in G); print('leave one out',l1)
# pairwise agreement among whole-atlas cohorts
M=x[x.grp.isin(full)].pivot_table(index=['region','hemi'],columns='grp',values='g'); C=M.corr().values; print('mean inter-cohort r',round(C[np.triu_indices(len(full),1)].mean(),2),'range',C[np.triu_indices(len(full),1)].min().round(2),C[np.triu_indices(len(full),1)].max().round(2))
