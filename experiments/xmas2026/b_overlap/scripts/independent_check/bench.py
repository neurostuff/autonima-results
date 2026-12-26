"""Independent recheck of 19_effect_on_benchmark.py with NiMARE itself: Studyset -> combine_analyses() -> MKDADensity + FDR. No fastmkda, no cached libraries."""
import json, sys, warnings, logging, copy; warnings.filterwarnings("ignore"); logging.disable(50)
from pathlib import Path; import numpy as np, yaml, pandas as pd
sys.path.insert(0,"/home/user/autonima-results/scripts"); from map_mask import brain_mask
from nimare.nimads import Studyset; from nimare.meta.cbma import MKDADensity; from nimare.correct import FDRCorrector
R=Path("/home/user/autonima-results"); N=Path("/home/user/neurometabench/data/nimads"); M=brain_mask(); Y=yaml.safe_load((R/"run_categories.yaml").read_text())["projects"]
def pick(ss,an,col):
    an=an[0] if isinstance(an,list) else an; keep={str(n["analysis"]) for n in an["notes"] if n["note"].get(col) is True}; st={}; 
    for s in ss["studies"]:
        for a in s["analyses"]:
            if str(a["id"]) not in keep: continue
            p=[dict(q,space=q.get("space") or "MNI") for q in a["points"] if len(q.get("coordinates") or [])==3 and all(isinstance(v,(int,float)) and np.isfinite(v) for v in q["coordinates"])]
            if p: st.setdefault(str(s["id"]),dict(s,id=str(s["id"]),name=str(s["id"]),analyses=[]))["analyses"].append(dict(a,name=str(a["id"]),points=p))
    return dict(id="x",name="x",studies=list(st.values()))
def fit(doc,merge,target=True):
    S=Studyset(copy.deepcopy(doc),target="mni152_2mm") if target else Studyset(copy.deepcopy(doc))
    if merge: S=S.combine_analyses()
    r=MKDADensity().fit(S.to_dataset() if not merge else S); c=FDRCorrector().transform(r)
    n=len(r.estimator.inputs_["id"]); return np.asarray(r.get_map("z").dataobj)[M],np.asarray(c.get_map("z_corr-FDR_method-indep").dataobj)[M],n
def r2(a,b): return np.corrcoef(a,b)[0,1]**2 if a.std() and b.std() else 0.
def dice(a,b): x,y=a>1.96,b>1.96; return 2*(x&y).sum()/(x.sum()+y.sum()) if x.sum()+y.sum() else np.nan
T=pd.read_csv("/home/user/autonima-results/experiments/xmas2026/b_overlap/tables/benchmark_merged.csv").set_index(["project","target"]); out=[]
for a in sys.argv[1:]:
    p,t=a.split(":"); col=json.loads((R/f"projects/{p}/nmb_mappings.json").read_text())["annotation_mappings"][t]; run=Y[p]["canonical"]["best"]
    E=pick(json.loads((N/p/"merged/nimads_studyset.json").read_text()),json.loads((N/p/"merged/nimads_annotation.json").read_text()),t)
    P=pick(json.loads((R/f"projects/{p}/{run}/outputs/nimads_studyset.json").read_text()),json.loads((R/f"projects/{p}/{run}/outputs/nimads_annotation.json").read_text()),col)
    base="baselines/all_reappraisal" if t=="maintain" else f"baselines/{t}"; b=R/f"projects/{p}/{base}/outputs"; B=pick(json.loads((b/"nimads_studyset.json").read_text()),json.loads((b/"nimads_annotation.json").read_text()),"all_analyses")
    q=T.loc[(p,t)]; mix=sum(len({x["space"] for z in s["analyses"] for x in z["points"]})>1 for s in P["studies"])
    print(f"## {p} {t} run={run} pipeline papers with mixed spaces across contrasts: {mix}")
    for m,tag in ((False,"separate"),(True,"merged")):
        e,ec,ne=fit(E,m); z,zc,nz=fit(P,m); d,_,nb=fit(B,m)
        print(tag,"n %d/%d (theirs %d/%d)"%(ne,nz,q[f"expert_{'contrasts' if not m else 'papers'}"],q[f"pipeline_{'contrasts' if not m else 'papers'}"]),"r2 %.4f (%.4f)"%(r2(e,z),q[f"r2_{tag}"]),"dice %.4f (%.4f)"%(dice(ec,zc),q[f"dice_{tag}"]),"base r2 %.4f (%.4f)"%(r2(e,d),q[f"r2_baseline_{tag}"]),"sig E %d (%d) P %d (%d)"%((ec>1.96).sum(),q[f"expert_sig_{tag}"],(zc>1.96).sum(),q[f"pipeline_sig_{tag}"]),"min q pipeline z_fdr max %.2f"%zc.max(),flush=True)
    if mix:
        z2,zc2,_=fit(P,True,target=False); print("   combine_analyses without converting spaces first: r2 with converted merge %.4f"%r2(z,z2),"sig",int((zc2>1.96).sum()))
