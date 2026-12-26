from core import *; import time
from nimare.nimads import Studyset; from nimare.meta.cbma import MKDADensity; from nimare.correct import FDRCorrector
P=foci("vbm_of_ptsd","nonptsdgtptsd_merged"); rows=[row(c) for p in P for c in p]; r=fit(rows)
print(V,len(K),"papers",len(P),"contrasts",len(rows),"nsig",r["nsig"])
import sys; sys.path.insert(0,"/home/user/autonima-results/scripts"); import mkda_fit
ss=json.loads((N/"nimads/vbm_of_ptsd/merged/nimads_studyset.json").read_text()); an=json.loads((N/"nimads/vbm_of_ptsd/merged/nimads_annotation.json").read_text())
z,zc,n=mkda_fit.fit(ss,mkda_fit.selected_ids(an,"nonptsdgtptsd_merged"))
print("nimare n",n,"nsig z_fdr>1.96",int((zc>1.96).sum()),"nsig>1.645",int((zc>1.645).sum()))
from scipy.stats import norm
mine=np.clip(norm.isf(r["tail"][r["cnt"]]),0,None); print("max|dz|",np.abs(mine-z[M]).max())
