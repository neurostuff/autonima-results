"""Does NiMARE treat each analysis as an experiment? One study with 3 analyses + 2 single-analysis studies."""
import warnings,logging; warnings.filterwarnings("ignore"); logging.disable(50)
import nimare, numpy as np
from nimare.nimads import Studyset
from nimare.meta.cbma import MKDADensity, ALE
rng=np.random.default_rng(0)
def an(i,n=6): return dict(id=i,name=i,metadata={"sample_sizes":[20]},points=[dict(coordinates=[float(x) for x in rng.integers(-30,30,3)],space="MNI",values=[]) for _ in range(n)],images=[])
same=an("p1_1")
import copy
def dup(k): d=copy.deepcopy(same); d["id"]=d["name"]=f"p1_{k}"; return d
ss=dict(id="x",name="x",studies=[dict(id="p1",name="p1",authors="",publication="",metadata={},analyses=[same,dup(2),dup(3)]),
  dict(id="p2",name="p2",authors="",publication="",metadata={},analyses=[an("p2_1")]),dict(id="p3",name="p3",authors="",publication="",metadata={},analyses=[an("p3_1")])])
S=Studyset(ss)
for est in (MKDADensity(null_method="approximate"),ALE(null_method="approximate")):
    r=est.fit(S); e=r.estimator
    print(nimare.__version__,type(est).__name__,"ids",list(e.inputs_["id"]),"max stat",[ (k,float(np.nanmax(v))) for k,v in r.maps.items() if k in("stat","z")], "'%s'"%e.description_[-90:].strip() if hasattr(e,"description_") else "")
