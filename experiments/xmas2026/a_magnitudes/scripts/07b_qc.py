"""Extraction QC. (1) do independent routes in the same row agree (means vs printed t/F/p/d)? (2) implausible CV = SE read as SD (3) extreme g (4) where signs come from (5) agreement with the blind second reading.
usage: 07b_qc.py <disorder> -> tables/qc_<k>.json + flags printed"""
import sys, json, pathlib, numpy as np, pandas as pd
B=pathlib.Path(__file__).resolve().parents[1]; k=sys.argv[1]; d=pd.read_csv(B/f'tables/effects_{k}.csv'); Q={}
Q['rows']=len(d); Q['rows_with_g']=int(d.g.notna().sum()); Q['route']=d.route.value_counts().to_dict()
Q['rows_censored_or_no_number']=int(d.g.isna().sum())
for o in ('g_stat','g_p','g_d'):
    if o not in d: continue
    x=d[d.g_means.notna()&d[o].notna()]
    if len(x)<3: continue
    dif=(x[o]-x.g_means); Q[f'means_vs_{o}']=dict(rows=len(x),papers=int(x.pmcid.nunique()),r=round(float(np.corrcoef(x.g_means,x[o])[0,1]),3),median_abs_diff=round(float(dif.abs().median()),3),sign_disagree=int(((x[o]*x.g_means)<0).sum()),diff_over_0p25=int((dif.abs()>.25).sum()))
    t=x.assign(dif=dif).groupby('id').agg(n=('dif','size'),mad=('dif',lambda v:v.abs().median()),bias=('dif','mean'))
    t['ratio']=[np.median(np.abs(x[x.id==i][o])/np.abs(x[x.id==i].g_means).clip(lower=.02)) for i in t.index]
    print(f'\nmeans vs {o}: tables with median |difference| > 0.15'); print(t[t.mad>.15].round(2).to_string())
# signs
w=d[d.g.notna()]; Q['sign_source_rows']=w.sign_source.value_counts().to_dict(); Q['sign_source_papers']=w.groupby('sign_source').pmcid.nunique().to_dict(); Q['share_sign_from_means']=round(float((w.sign_source=='means').mean()),3)
h=w[w.sign_source=='means'].header_ok; Q['mean_signed_rows_header_confirms']={str(a):int(b) for a,b in h.value_counts(dropna=False).items()}
print('\nheader contradicts or does not confirm the patient/control columns'); print(w[(w.sign_source=='means')&(w.header_ok!=True)].groupby('id').agg(n=('g','size'),ok=('header_ok','first'),pat=('patients','first'),ctl=('controls','first')).to_string())
b=w[w.pat_mean.notna()&w.ctl_mean.notna()&(w.pat_mean!=w.ctl_mean)]; s=np.sign(b.pat_mean-b.ctl_mean); L={}
for col,lab in (('stat','stat_sign'),('d','d_sign')):
    if col not in b: continue
    q=b[b[lab].isin(['pat-ctl','ctl-pat'])&b[col].notna()&(b[col]!=0)&((b.stat_type!='F')|(col=='d'))]; v=np.sign(q[col])*np.where(q[lab]=='pat-ctl',1,-1); L[lab]=dict(rows=len(q),agree=int((v==s[q.index]).sum()))
    if (v!=s[q.index]).any(): print('label sign contradicts means:',q[v!=s[q.index]].groupby('id').size().to_dict())
Q['reader_sign_labels_checked_against_means']=L
# within-table CV against the typical CV of that region
c=d[d.cv_ctl.notna()].copy(); med=c.groupby('region').cv_ctl.median(); c['rel']=c.cv_ctl/c.region.map(med); t=c.groupby('id').agg(rel=('rel','median'),disp=('disp','first'),n=('rel','size'))
print('\nCV far from typical for the region (SE taken as SD, or the reverse?)'); print(t[(t.rel<.45)|(t.rel>2.2)].round(2).to_string())
print('\n|g| > 1.3'); print(d[d.g.abs()>1.3][[x for x in ['id','patients','region','hemi','n_pat','n_ctl','g','g_stat','g_p','cells'] if x in d]].to_string(max_colwidth=130) if (d.g.abs()>1.3).any() else 'none')
f=B/f'tables/effects_{k}_second.csv'
if f.exists():
    e=pd.read_csv(f)
    m1=pd.read_csv(B/f'tables/table_decisions_{k}.csv').set_index('id'); m2=pd.read_csv(B/f'tables/table_decisions_{k}_second.csv').set_index('id'); ids=[i for i in m2.index if i in m1.index]
    Q['blind']=dict(tables=len(ids),usable_agree=int(sum(m1.usable[i]==m2.usable[i] for i in ids)),selection_agree=int(sum(m1.selection[i]==m2.selection[i] for i in ids if m1.usable[i] and m2.usable[i])),selection_n=int(sum(bool(m1.usable[i] and m2.usable[i]) for i in ids)))
    a=d[d.id.isin(ids)].groupby(['id','region','hemi']).g.mean(); b=e[e.id.isin(ids)].groupby(['id','region','hemi']).g.mean(); j=pd.concat([a.rename('a'),b.rename('b')],axis=1); both=j.dropna()
    Q['blind'].update(cells_first=int(a.notna().sum()),cells_second=int(b.notna().sum()),cells_both=len(both),identical=int((abs(both.a-both.b)<.005).sum()),r=round(float(np.corrcoef(both.a,both.b)[0,1]),4) if len(both)>2 else None,sign_flips=int(((both.a*both.b)<0).sum()))
    for i in ids:
        if m1.usable[i]!=m2.usable[i] or (m1.usable[i] and m1.selection[i]!=m2.selection[i]): print('DISAGREE',i,m1.usable[i],m1.selection[i],'|',m1.evidence[i],'||',m2.usable[i],m2.selection[i],'|',m2.evidence[i],m2.reason[i])
    x=j[(j.a-j.b).abs()>.005]; print('\nblind value differences'); print(x.round(3).to_string()); y=j[j.a.isna()!=j.b.isna()]; print('cells found by one reader only'); print(y.round(3).to_string())
json.dump(Q,open(B/f'tables/qc_{k}.json','w'),indent=1); print(json.dumps(Q,indent=1))
