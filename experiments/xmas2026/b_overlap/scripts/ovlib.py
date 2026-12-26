"""Shared helpers: loading a target's library, map comparison including clusters, and a random-merge null."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT.parent / "common")); sys.path.insert(0, str(ROOT.parents[2] / "scripts"))
import fastmkda as f
from map_mask import brain_mask
N = Path("/home/user/neurometabench/data"); T = pd.read_csv(N / "selected_targets.csv"); BM = brain_mask(); S26 = ndimage.generate_binary_structure(3, 3)
def lib(pr): return f.MapLibrary.build(f.load_json(N / f"nimads/{pr}/merged/nimads_studyset.json"), ROOT.parent / f"common/work/gold_{pr}.npz")
def annot(pr): return f.load_json(N / f"nimads/{pr}/merged/nimads_annotation.json")
def clusters(sig):
    v = np.zeros(BM.shape, bool); v[BM] = sig; l, n = ndimage.label(v, S26); lab = l[BM]; sz = np.bincount(lab, minlength=n + 1); return lab, [i for i in range(1, n + 1) if sz[i] >= 10]
def compare(a, b, clus=True):
    x, y = a.z_fdr > f.Z_THR, b.z_fdr > f.Z_THR
    r = dict(r2=f.r2(a.z, b.z), dice=f.dice(a.z_fdr, b.z_fdr), sig_before=int(x.sum()), sig_after=int(y.sum()), lost=int((x & ~y).sum()), gained=int((~x & y).sum()))
    if clus:
        lx, cx = clusters(x); ly, cy = clusters(y)
        r |= dict(clusters_before=len(cx), clusters_after=len(cy), clusters_lost=sum(not y[lx == c].any() for c in cx), clusters_gained=sum(not x[ly == c].any() for c in cy))
    return r
