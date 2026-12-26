"""Plausibility filter + one estimate per paper x cohort x region x hemisphere. Rules 7-16 in PREDICTION.md. Never reads an ENIGMA file.
usage: 09_clean.py <disorder> -> tables/effects_<k>_filtered.csv (every row with its verdict), tables/estimates_<k>.csv (filtered) and tables/estimates_<k>_nofilter.csv"""
import sys, json, math, re, pathlib, numpy as np, pandas as pd
B=pathlib.Path(__file__).resolve().parents[1]
ROUTES=['means','d','stat','diff','p']; RANK={'complete':0,'apriori':1,'sigonly':2}
def ulp(txt):
    m=re.search(r'\d+(?:[\.·,](\d+))?',str(txt).replace(' ','')); return 10.0**-len(m.group(1)) if m and m.group(1) else 1.0
def flag(d):
    d=d.copy(); F=[[] for _ in range(len(d))]; d=d.reset_index(drop=True)
    ratio=(d.cv_ctl<1)                                     # z-scores have no meaningful CV or percent difference
    med=d[ratio&(d.disp!='unknown')].groupby(['id','region']).cv_ctl.median().groupby('region').median(); rel=(d.cv_ctl/d.region.map(med)).where(ratio); trel=rel.groupby(d.id).transform('median')
    # table scale x region size, by median polish on log means (units, ICV scaling and left+right sums drop out)
    m=d[(d.measure=='volume')&(d.ctl_mean>0)&(d.pat_mean>0)&ratio].copy(); m['key']=m.id+'|'+(m.hemi=='B').astype(str); m['y']=np.log(m.ctl_mean); a=pd.Series(0.0,index=m.key.unique()); b=pd.Series(0.0,index=m.region.unique())
    for _ in range(25): a=(m.y-m.region.map(b)).groupby(m.key).median(); b=(m.y-m.key.map(a)).groupby(m.region).median()
    fit=m.key.map(a)+m.region.map(b); r1=(m.y-fit).abs(); r2=(np.log(m.pat_mean)-fit).abs(); off=pd.concat([r1,r2],axis=1).max(axis=1)>math.log(1.6)
    for i,r in d.iterrows():
        f=F[i]
        if pd.isna(r.get('g_means')): continue
        if r.disp=='unknown': f.append('disp_unknown')
        if pd.notna(trel[i]) and (trel[i]<.4 or trel[i]>2.5): f.append('cv_table')
        s1,s2=(float(pd.to_numeric(r.get(q),errors='coerce')) for q in('pat_sd','ctl_sd'))      # CI/IQR pairs are strings -> not tested
        k1,k2=(math.sqrt(r.n_pat),math.sqrt(r.n_ctl)) if r.disp=='SE' else (1,1)
        if s1>0 and s2>0 and max(s1*k1/(s2*k2),s2*k2/(s1*k1))>3: f.append('sd_ratio')
        if ratio[i] and abs(r.pat_mean/r.ctl_mean-1)>(.30 if r.measure=='volume' else .12): f.append('pct_diff')
        if r.measure=='thickness' and ratio[i] and not (1<=r.pat_mean<=5 and 1<=r.ctl_mean<=5): f.append('thickness_range')
        if i in off.index and off[i]: f.append('volume_scale')
        c=json.loads(r.cells); sp=abs((r.pat_mean-r.ctl_mean)/r.g_means) if r.g_means else (s2*k2 if s2==s2 else np.nan)
        if 'pat_mean' in c and 'ctl_mean' in c and sp==sp and sp>0 and max(ulp(c['pat_mean']),ulp(c['ctl_mean']))>.5*sp and 'e' not in str(c['pat_mean']): f.append('rounding')
    d['flags']=[';'.join(f) for f in F]; g2=[]; rt=[]; dr=[]
    for i,r in d.iterrows():
        av=[(q,r.get('g_'+q)) for q in ROUTES if pd.notna(r.get('g_'+q)) and not(q=='means' and F[i])]
        why=''
        if not av: why='no_number' if pd.isna(r.g) else 'refused_no_other_route'
        elif max(v for _,v in av)-min(v for _,v in av)>.5: why='routes_disagree'
        elif abs(av[0][1])>1.5: why='g_over_1.5'
        g2.append(av[0][1] if av and not why else np.nan); rt.append(av[0][0] if av and not why else ''); dr.append(why)
    d['g_f']=g2; d['route_f']=rt; d['dropped']=dr; return d
def cohort(k,d):
    c=pd.read_csv(B/f'tables/cohorts_{k}.csv',keep_default_na=False); out=[]
    for r in d.itertuples():
        t=''
        for q in c[c.pmcid==r.pmcid].itertuples():
            if q.match=='' or q.match in r.id or q.match in str(r.patients): t=q.tags or t
        out.append(t or r.pmcid)
    d['tags']=out
    for x in('enigma_overlap','regions_from_enigma'): d[x]=d.pmcid.map(c.drop_duplicates('pmcid').set_index('pmcid')[x]).fillna(0).astype(int) if x in c else 0
    a=pd.read_csv(B/f'tables/age_gaps_{k}.csv',keep_default_na=False); d['age_gap']=0.0; d['age_adj']=0
    for q in a.itertuples():
        h=(d.pmcid==q.pmcid)&(d.patients.astype(str).str.startswith(q.match) if q.match and q.match!='UBC' else (d.patients.astype(str).str.contains('UBC') if q.match else True)); d.loc[h,'age_gap']=q.gap; d.loc[h,'age_adj']=q.adjusted; assert h.any(),q
    return d
def combine(d,gc,classes=('complete','apriori'),age='primary'):
    """rows -> one estimate per paper x cohort x region x hemisphere"""
    x=d[d[gc].notna()&d.selection.isin(classes)&((d.age_gap<=10)|((d.age_adj==1)&(age=='primary')))].copy(); x['rk']=x.selection.map(RANK); x['N']=x.n_pat+x.n_ctl; o=[]
    for (p,t,reg),h in x.groupby(['pmcid','tags','region']):
        q=h.groupby('id').agg(rk=('rk','min'),N=('N','max')).reset_index().sort_values(['rk','N','id'],ascending=[True,False,True]); h=h[h.id==q.id.iloc[0]]
        if set(h.hemi)&{'L','R'}: h=h[h.hemi!='B']
        for hm,w in h.groupby('hemi'):
            w=w.drop_duplicates(['patients','controls','n_pat',gc]); parts=[]
            for _,u in w.groupby(['controls','n_ctl']):        # blocks with the same controls
                if len(u)>1 and u.patients.nunique()<len(u): u=u.groupby('patients',as_index=False).agg({**{c:'first' for c in('n_pat','n_ctl')},gc:'mean'})
                n=u.n_pat.values.astype(float); nc=float(u.n_ctl.iloc[0]); g=u[gc].values.astype(float); a=n/n.sum(); v=1/n+1/nc+g**2/(2*(n+nc)); C=np.outer(np.ones(len(n)),np.ones(len(n)))/nc; np.fill_diagonal(C,v)
                parts.append(((a*g).sum(),a@C@a,n.sum(),nc))
            iv=np.array([1/z[1] for z in parts]); G=sum(i*z[0] for i,z in zip(iv,parts))/iv.sum()
            o.append(dict(pmcid=p,tags=t,region=reg,hemi=hm,tissue=h.tissue.iloc[0],g=G,v=1/iv.sum(),n_pat=sum(z[2] for z in parts),n_ctl=sum(z[3] for z in parts),selection=h.selection.iloc[0],stratum='/'.join(sorted(set(map(str,h.stratum)))),method=h.method.iloc[0],sign_means=int((h.sign_source=='means').all()),enigma_overlap=h.enigma_overlap.iloc[0],regions_from_enigma=h.regions_from_enigma.iloc[0],table=h.id.iloc[0],n_groups=len(w)))
    return pd.DataFrame(o)
if __name__=='__main__':
    k=sys.argv[1]; d=pd.read_csv(B/f'tables/effects_{k}.csv'); d=cohort(k,flag(d)); d.to_csv(B/f'tables/effects_{k}_filtered.csv',index=False)
    had=d.g.notna(); S=dict(rows_with_g=int(had.sum()),papers_with_g=int(d[had].pmcid.nunique()),dropped={a:int(b) for a,b in d[had&(d.dropped!='')].dropped.value_counts().items()},rows_dropped=int((had&(d.dropped!='')).sum()),papers_touched=int(d[had&(d.dropped!='')].pmcid.nunique()),means_flags={a:int(b) for a,b in d.loc[had&(d['flags']!=''),'flags'].str.split(';').explode().value_counts().items()},rows_switched_route=int((had&(d.dropped=='')&(d.route!=d.route_f)).sum()),rows_age_gap_excluded=int((had&(d.age_gap>10)&(d.age_adj==0)).sum()))
    for nm,gc in(('','g_f'),('_nofilter','g')):
        for cl,cs in(('',('complete','apriori')),('_all',('complete','apriori','sigonly'))): combine(d,gc,cs).to_csv(B/f'tables/estimates_{k}{nm}{cl}.csv',index=False)
    e=pd.read_csv(B/f'tables/estimates_{k}.csv'); S['estimates']=len(e); S['papers_in_estimates']=int(e.pmcid.nunique()); json.dump(S,open(B/f'tables/filter_{k}.json','w'),indent=1); print(json.dumps(S,indent=1))
    print(d[had&(d.dropped!='')].groupby(['id','dropped']).agg(n=('g','size'),lo=('g','min'),hi=('g','max'),why=('flags','first')).round(2).to_string())
    print('switched:',d[had&(d.dropped=='')&(d.route!=d.route_f)].groupby('id').agg(n=('g','size'),why=('flags','first'),to=('route_f','first')).to_string())
