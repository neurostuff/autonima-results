"""Fast, exact re-implementation of the lab's map fit (MKDADensity, 10 mm, approximate null, FDR-BH).

MKDA's statistic is just "how many experiments have a focus within 10 mm of this voxel", and NiMARE's
approximate null is the Poisson-binomial distribution of that count. So each experiment needs its
binary 10 mm map computed once; every refit after that is a sum of rows plus a table lookup
(milliseconds, not ~20 s). This makes resampling, multiverse and value-of-information studies possible.

    lib = MapLibrary.build(studyset_dict, cache_path)   # once per studyset (NiMARE makes the rows)
    fit = lib.fit(ids)                                  # ids = analysis ids; -> z, z_fdr, n
    fit = lib.fit(ids, groups={id: sample_key})         # merge analyses of one sample into 1 experiment
    r2(fit.z, ref.z), dice(fit.z_fdr, ref.z_fdr)

validate.py checks it against scripts/mkda_fit.fit (autonima 0.1.1 + NiMARE 0.21.0).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

Z_THR = 1.96  # the lab's threshold on the FDR-corrected z map (scripts/compare_meta_to_benchmark.py)


@dataclass
class Fit:
    z: np.ndarray       # raw z, brain voxels only
    z_fdr: np.ndarray   # BH-corrected z
    count: np.ndarray   # experiments active per voxel
    n: int


def poisson_binomial(p: np.ndarray) -> np.ndarray:
    h = np.ones(1)
    for q in p:
        h = np.convolve(h, [1 - q, q])
    return h


class MapLibrary:
    def __init__(self, ids, rows: sp.csr_matrix):
        self.ids = [str(i) for i in ids]
        self.index = {i: k for k, i in enumerate(self.ids)}
        self.rows = rows.tocsr().astype(np.float32)
        self.prop = np.asarray(self.rows.mean(axis=1)).ravel()

    # ---- building -------------------------------------------------------------------------------
    @classmethod
    def build(cls, studyset: dict, cache: str | Path | None = None, ids=None) -> "MapLibrary":
        cache = Path(cache) if cache else None
        if cache and cache.exists():
            d = np.load(cache, allow_pickle=False)
            m = sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
            return cls(d["ids"].tolist(), m)
        from autonima.meta import _select_studyset_data
        from nimare.meta.kernel import MKDAKernel
        from nimare.nimads import Studyset

        all_ids = [a["id"] for s in studyset["studies"] for a in s["analyses"]] if ids is None else list(ids)
        sub = _select_studyset_data(studyset, all_ids)[0]
        ds = Studyset(sub).to_dataset()
        mask = ds.masker.mask_img.get_fdata() > 0
        out_ids, blocks = [], []
        exp_ids = list(ds.ids)
        for start in range(0, len(exp_ids), 200):
            chunk = ds.slice(exp_ids[start:start + 200])
            maps = MKDAKernel(r=10, value=1).transform(chunk, return_type="image")
            order = _kernel_order(chunk)
            for eid, img in zip(order, maps):
                blocks.append(sp.csr_matrix(np.asarray(img.dataobj)[mask] > 0, dtype=np.float32))
                out_ids.append(eid)
        # dataset ids are "<study>-<analysis>"; map back to the analysis id
        back = {f"{s['id']}-{a['id']}": a["id"] for s in sub["studies"] for a in s["analyses"]}
        lib = cls([back[i] for i in out_ids], sp.vstack(blocks))
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            m = lib.rows
            np.savez_compressed(cache, data=m.data, indices=m.indices, indptr=m.indptr,
                                shape=np.array(m.shape), ids=np.array(lib.ids))
        return lib

    # ---- fitting --------------------------------------------------------------------------------
    def valid(self, ids):
        seen, out = set(), []
        for i in ids:
            i = str(i)
            if i in self.index and i not in seen:
                seen.add(i)
                out.append(i)
        return out

    def experiments(self, ids, groups=None) -> sp.csr_matrix:
        k = [self.index[i] for i in self.valid(ids)]
        m = self.rows[k]
        if groups is None:
            return m
        keys = [groups.get(self.ids[j], self.ids[j]) for j in k]
        uniq = {g: n for n, g in enumerate(dict.fromkeys(keys))}
        g = sp.csr_matrix((np.ones(len(k), np.float32), ([uniq[x] for x in keys], range(len(k)))))
        merged = (g @ m).tocsr()
        merged.data[:] = 1.0
        return merged

    def fit(self, ids, groups=None) -> Fit:
        return fit_rows(self.experiments(ids, groups))


def fit_rows(m: sp.csr_matrix) -> Fit:
    n = m.shape[0]
    count = np.asarray(m.sum(axis=0)).ravel().round().astype(int)
    pmf = poisson_binomial(np.asarray(m.mean(axis=1)).ravel())
    tail = np.clip(np.cumsum(pmf[::-1])[::-1], np.finfo(float).tiny, 1.0)
    # NiMARE floors p at the smallest non-zero value of the null histogram's survival function
    p = tail[count]
    z = np.clip(norm.isf(p), 0, None)
    # NiMARE 0.21 turns the raw p into z one-tailed but the FDR-corrected p into z TWO-tailed, so
    # z_fdr > 1.96 is q < 0.05 (which is why the lab thresholds this map at 1.96, not 1.645).
    return Fit(z=z, z_fdr=np.clip(norm.isf(bh(p) / 2), 0, None), count=count, n=n)


def bh(p: np.ndarray) -> np.ndarray:
    o = np.argsort(p)
    r = p[o] * len(p) / np.arange(1, len(p) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty_like(r)
    out[o] = np.clip(r, 0, 1)
    return out


def r2(a, b) -> float:
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def dice(a, b, thr: float = Z_THR) -> float:
    x, y = a > thr, b > thr
    s = x.sum() + y.sum()
    return float(2 * (x & y).sum() / s) if s else float("nan")


def _kernel_order(ds):
    """Experiment order used by KernelTransformer.transform(return_type='image')."""
    return sorted(ds.coordinates["id"].unique())


def load_annotation_ids(annotation, column) -> list[str]:
    if isinstance(annotation, list):
        annotation = annotation[0] if annotation else {}
    return [n["analysis"] for n in annotation.get("notes", []) if n["note"].get(column) is True]


def load_json(p):
    return json.loads(Path(p).read_text())
