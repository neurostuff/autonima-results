"""Own MKDA code: foci -> 10 mm binary maps -> Poisson-binomial p -> BH. No use of fastmkda."""
import json, warnings, logging, sys, numpy as np, pandas as pd, scipy.sparse as sp
from pathlib import Path
warnings.filterwarnings("ignore"); logging.disable(50)
N=Path("/home/user/neurometabench/data"); OUT=Path(__file__).parent
import nibabel as nib
from nimare.utils import get_template
MIMG=get_template("mni152_2mm",mask="brain"); M=MIMG.get_fdata()>0; AFF=MIMG.affine; SH=M.shape; V=int(M.sum())
FLAT=np.full(M.size,-1,np.int32); FLAT[np.flatnonzero(M.ravel())]=np.arange(V)
VOX=np.argwhere(M)                      # ijk of masked voxels
g=np.mgrid[-5:6,-5:6,-5:6].reshape(3,-1).T; K=g[(g**2).sum(1)*4<=100]
def foci(project,target):
    """list of papers -> list of contrasts -> (ijk) from NiMARE's own coordinate handling."""
    from nimare.nimads import Studyset
    ss=json.loads((N/f"nimads/{project}/merged/nimads_studyset.json").read_text()); an=json.loads((N/f"nimads/{project}/merged/nimads_annotation.json").read_text())
    an=an[0] if isinstance(an,list) else an; keep={n["analysis"] for n in an["notes"] if n["note"].get(target) is True}
    st=[]
    for s in ss["studies"]:
        a=[]
        for x in s["analyses"]:
            if x["id"] not in keep: continue
            pts=[dict(p,space=p.get("space") or "MNI") for p in x["points"] if len(p.get("coordinates") or [])==3 and all(isinstance(c,(int,float)) and np.isfinite(c) for c in p["coordinates"])]
            if pts: a.append(dict(x,name=x["id"],points=pts))
        if a: st.append(dict(s,name=s["id"],analyses=a))
    c=Studyset(dict(id="t",name="t",studies=st),target="mni152_2mm").coordinates
    from nimare.utils import mm2vox
    ijk=mm2vox(c[["x","y","z"]].values.astype(float),AFF)
    c=c.assign(i=ijk[:,0],j=ijk[:,1],k=ijk[:,2])
    return [[d[["i","j","k"]].values.astype(int) for _,d in q.groupby("contrast_id",sort=False)] for _,q in c.groupby("study_id",sort=False)]
PAD=8; SP=tuple(np.array(SH)+2*PAD); LUT=np.full(np.prod(SP),V,np.int32); _v=VOX+PAD; LUT[_v[:,0]*SP[1]*SP[2]+_v[:,1]*SP[2]+_v[:,2]]=np.arange(V)
KF=K[:,0]*SP[1]*SP[2]+K[:,1]*SP[2]+K[:,2]; _buf=np.zeros(V+1,bool)
def row(ijk):
    ijk=np.clip(ijk,-2,np.array(SH)+1)+PAD
    f=LUT[((ijk[:,0]*SP[1]*SP[2]+ijk[:,1]*SP[2]+ijk[:,2])[:,None]+KF[None]).ravel()]
    _buf[f]=True; _buf[V]=False; o=np.flatnonzero(_buf); _buf[f]=False; return o
def fit(rows):
    """rows: list of active-voxel index arrays, one per experiment. Returns min BH q, min p, k at max, and #sig"""
    cnt=np.bincount(np.concatenate(rows),minlength=V); pr=np.array([len(r) for r in rows])/V
    h=np.ones(1)
    for q in pr: h=np.convolve(h,[1-q,q])
    tail=np.clip(np.cumsum(h[::-1])[::-1],1e-300,1); m=len(tail); f=np.bincount(cnt,minlength=m)     # voxels at each count
    ge=np.cumsum(f[::-1])[::-1]                                                                      # voxels with count >= c
    q=tail*V/np.maximum(ge,1); present=np.flatnonzero(f); qq=q[present]                              # BH: step-up on ties
    sig_c=present[qq<=.05]; nsig=int(ge[sig_c.min()]) if len(sig_c) else 0
    return dict(nsig=nsig,bonf=bool(tail[cnt.max()]*V<=.05),pmin=float(tail[cnt.max()]),kmax=int(cnt.max()),cnt=cnt,tail=tail)
def merge(paper_rows): return np.unique(np.concatenate(paper_rows))
