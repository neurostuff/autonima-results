import sys,json; sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_a/copy/scripts')
from magpool import *
E=profiles(); e=pd.read_csv(B/'tables/estimates_scz.csv'); P=Pool(e); T=P.tab.copy(); key=list(T[['tissue','region','hemi']].itertuples(index=False,name=None)); T['y']=E.loc[key].scz.values; X=E.loc[key].reset_index(drop=True)
sub=(T.tissue=='sub').values; c=~sub
R=lambda a,b:round(float(r_(np.asarray(a,float),np.asarray(b,float))),3)
print('all',R(T.g,T.y),'sub',R(T.g[sub],T.y[sub]),'cort',R(T.g[c],T.y[c]))
# (i) class contrast only: predict each region by its class mean
cm=T.groupby('tissue').y.transform('mean'); gm=T.groupby('tissue').g.transform('mean')
print('class-mean-only r with g',R(cm,T.g),'share of variance in g/y between classes',round(((gm-T.g.mean())**2).sum()/((T.g-T.g.mean())**2).sum(),3),round(((cm-T.y.mean())**2).sum()/((T.y-T.y.mean())**2).sum(),3))
w=lambda x:x-x.groupby(T.tissue).transform('mean'); print('pooled within-class r (class means removed)',R(w(T.g),w(T.y)))
wb=[]; 
for b in P.boot: 
    x=pd.Series(b); wb.append(r_(w(x).values,w(T.y).values))
print('   boot',ci(np.array(wb)))
# (ii) hemisphere pairs
A=T.groupby(['tissue','region'])[['g','y']].mean().reset_index(); s=A.tissue=='sub'
print('L/R averaged: all',len(A),R(A.g,A.y),'sub',s.sum(),R(A.g[s],A.y[s]),'cort',(~s).sum(),R(A.g[~s],A.y[~s]))
rng=np.random.default_rng(0)
for lab,x in(('all',A),('sub',A[s]),('cort',A[~s])):
    b=[r_(z.g.values,z.y.values) for z in (x.iloc[rng.integers(0,len(x),len(x))] for _ in range(4000))]; print('  region(pair) bootstrap',lab,ci(np.array(b)))
# both: cohorts and regions
pi=A.reset_index(drop=True); 
def two(mask,n=2000):
    out=[]; k=T[['tissue','region']].apply(tuple,axis=1); reg=[r for r in dict.fromkeys(k[mask])]; idx={r:np.where((k==r).values)[0] for r in reg}
    for b in P.boot[:n]:
        ch=np.concatenate([idx[reg[i]] for i in rng.integers(0,len(reg),len(reg))]); out.append(r_(b[ch],T.y.values[ch]))
    return ci(np.array(out))
print('  cohort x region bootstrap all/sub/cort',two(np.ones(len(T),bool)),two(sub),two(c))
print('L-R corr: g',R(T[c&(T.hemi=='L')].sort_values('region').g,T[c&(T.hemi=='R')].sort_values('region').g),'enigma',R(T[c&(T.hemi=='L')].sort_values('region').y,T[c&(T.hemi=='R')].sort_values('region').y))
# (iii) leave regions out
def drop(rs,lab):
    k=~T.region.isin(rs); print('drop',lab,'all',R(T.g[k],T.y[k]),'sub',R(T.g[k&sub],T.y[k&sub]) if (k&sub).sum()>2 else '','cort',R(T.g[k&c],T.y[k&c]))
drop(['hippo'],'hippo'); drop(['hippo','amyg','thal','accumb'],'hippo,amyg,thal,accumb'); drop(['pal','put','caud'],'basal ganglia'); drop(['hippo','thal','caud','amyg'],'ventricle-adjacent hippo thal caud amyg'); drop(['pal'],'pallidum')
j=[(r,R(T.g[c&(T.region!=r)],T.y[c&(T.region!=r)])) for r in T.region[c].unique()]; j.sort(key=lambda z:z[1]); print('cort leave one region pair out: lowest',j[:4],'highest',j[-3:])
j=[(r,R(T.g[sub&(T.region!=r)],T.y[sub&(T.region!=r)])) for r in T.region[sub].unique()]; print('sub LOO',j)
low=['pericalcarine','cuneus','lingual','lateraloccipital']; drop(low,'occipital'); drop(low+['postcentral','superiorparietal'],'occipital+postcentral+SPL')
# (iv) baselines from control means of whole-atlas tables
F=pd.read_csv(B/'tables/effects_scz.csv'); th=F[(F.measure=='thickness')&F.ctl_mean.between(1,5)&(F.selection=='complete')]; mt=th.groupby(['region','hemi']).ctl_mean.mean(); T['thick']=[mt.get((r,h),np.nan) for r,h in zip(T.region,T.hemi)]
vol=F[(F.measure=='volume')&(F.selection=='complete')&F.hemi.isin(['L','R'])&F.ctl_mean.between(200,15000)]; mv=np.log(vol.groupby(['region','hemi']).ctl_mean.median()); T['lvol']=[mv.get((r,h),np.nan) for r,h in zip(T.region,T.hemi)]
import numpy as _n
lab=pd.read_csv(B/'work/enigma/enigmatoolbox/datasets/parcellations/aparc_fsa5.csv',header=None).values.ravel().astype(int); NAMES='bankssts caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform inferiorparietal inferiortemporal isthmuscingulate lateraloccipital lateralorbitofrontal lingual medialorbitofrontal middletemporal parahippocampal paracentral parsopercularis parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal superiortemporal supramarginal frontalpole temporalpole transversetemporal insula'.split()
nv=len(lab)//2; siz={}
for h,l in(('L',lab[:nv]),('R',lab[nv:])):
    u=[z for z in np.unique(l) if z>0]; u=[z for z in u if z not in(4,39)] if len(u)==35 else u
    for n_,z in zip(NAMES,u): siz[(n_,h)]=np.log((l==z).sum())
T['size']=[siz.get((r,h),np.nan) for r,h in zip(T.region,T.hemi)]
def part(a,b,z): Rr=lambda y:y-np.polyval(np.polyfit(z,y,1),z); return R(Rr(np.asarray(a,float)),Rr(np.asarray(b,float)))
print('cortex: g~thickness',R(T.g[c],T.thick[c]),'ENIGMA~thickness',R(T.y[c],T.thick[c]),'partial g~ENIGMA | thickness',part(T.g[c],T.y[c],T.thick[c]))
print('cortex: g~log size',R(T.g[c],T['size'][c]),'ENIGMA~size',R(T.y[c],T['size'][c]),'partial | size',part(T.g[c],T.y[c],T['size'][c]))
Z=np.c_[np.ones(c.sum()),T['size'][c],T.thick[c]]; rs=lambda y:y-Z@np.linalg.lstsq(Z,y,rcond=None)[0]; print('cortex partial | size+thickness',R(rs(T.g[c].values),rs(T.y[c].values)))
print('subcortex: g~log vol',R(T.g[sub],T.lvol[sub]),'ENIGMA~log vol',R(T.y[sub],T.lvol[sub]))
for d in('bipolar','ocd','mdd','antisocial'): print(d,'cort r(g)',R(T.g[c],X[d][c.values if hasattr(c,'values') else c]),'partial scz|',d,part(T.g[c],T.y[c],X[d].values[c]),'partial',d,'|scz',part(T.g[c],X[d].values[c],T.y[c]),'| sub',R(T.g[sub],X[d].values[sub]))
T.to_csv('../trivial_regions.csv',index=False)
