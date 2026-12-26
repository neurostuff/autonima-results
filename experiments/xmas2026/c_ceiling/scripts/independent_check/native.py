import sys,json,warnings,logging; warnings.filterwarnings('ignore'); logging.disable(30)
from blind import *; sys.path.insert(0,str(R/'scripts'))
import copy
from nimare.nimads import Studyset; from nimare.meta.cbma.mkda import MKDADensity
def sub(ss,ids):
    ss=copy.deepcopy(ss)
    for s in ss['studies']: s['analyses']=[a for a in s['analyses'] if str(a['id']) in ids and a['points']]
    ss['studies']=[s for s in ss['studies'] if s['analyses']]; return ss
for p,t in (('emotion_regulation_2022','increase'),('decision_making','perceptual_dm_july2019')):
    E,EM,P,PM=load(p,t); g=N/f'data/nimads/{p}/merged'; run=cat[p]['canonical']['best']; o=R/f'projects/{p}/{run}/outputs'
    for lab,S,M,ssf,npz in (('expert',E,EM,g/'nimads_studyset.json',W/f'gold_{p}.npz'),('pipeline',P,PM,o/'nimads_studyset.json',W/f'run_{p}__{run}.npz')):
        idx,_=rows(npz); inv_={v:k for k,v in idx.items()}; rr=fl(S,list(S)); ids={inv_[r] for r in rr}
        ds=Studyset(sub(L(ssf),ids)).to_dataset(); est=MKDADensity(null_method='approximate',kernel__r=10); res=est.fit(ds)
        z=res.get_map('z',return_type='array').ravel(); mine=zmap(M,rr); print(p,t,lab,'n exp',len(ds.ids),len(rr),'vox',z.size,mine.size,'max|dz| %.2e r2 %.6f'%(np.abs(np.clip(z,0,None)-mine).max() if z.size==mine.size else -1, cc(np.clip(z,0,None),mine)**2 if z.size==mine.size else -1),flush=True)
