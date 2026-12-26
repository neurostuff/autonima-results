"""Shared pieces for the audit simulation: exact, fast "what if" refits.

MKDA's z is a table lookup on a count (common/fastmkda.py). So the effect of adding or removing a few
experiments needs only (1) the new null, obtained by multiplying or dividing the Poisson-binomial
polynomial by one factor per experiment, and (2) a histogram of the touched voxels by old count and
change. That makes one exact leave-one-out r2 cost well under a millisecond instead of ~20 s in NiMARE.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.signal import lfilter
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
BET = HERE.parent
COMMON = BET.parent / "common"
ROOT = BET.parents[2]
NMB = ROOT.parent / "neurometabench/data"
sys.path[:0] = [str(COMMON), str(ROOT / "scripts")]
import fastmkda as fm  # noqa: E402

INITIAL = dict(cue_reactivity="v1", decision_making="v1", dementia="v1", emotion_regulation_2022="v2",
               executive_function="v1", problem_solving="v1", social="v2", vbm_of_ptsd="v1",
               vbm_of_substance_use="v1")
UNTUNED = dict(cue_reactivity="v4", decision_making="v2", dementia="v3", emotion_regulation_2022="v2",
               executive_function="v1", problem_solving="v1", social="v3", vbm_of_ptsd="v1",
               vbm_of_substance_use="v2")
KS = (5, 10, 20, 50, 100)
TINY = np.finfo(float).tiny


def ztable(pmf):
    return np.clip(norm.isf(np.clip(np.cumsum(pmf[::-1])[::-1], TINY, 1.0)), 0, None)


def pb_remove(pmf, q):
    return lfilter([1 / (1 - q)], [1, q / (1 - q)], pmf)[:-1]


def pb_add(pmf, q):
    return np.convolve(pmf, [1 - q, q])


def pb_tree(p):
    """Exact Poisson-binomial by a product tree (all terms positive, so no loss of relative accuracy)."""
    P = [np.array([1 - q, q]) for q in p]
    while len(P) > 1:
        P = [np.convolve(P[i], P[i + 1]) if i + 1 < len(P) else P[i] for i in range(0, len(P), 2)]
    return P[0] if P else np.ones(1)


class RowBank:
    """Rows of the pipeline library and of the expert library behind one index."""

    def __init__(self, libs: dict[str, fm.MapLibrary]):
        self.index, blocks = {}, []
        for tag, lib in libs.items():
            for i in lib.ids:
                self.index[f"{tag}:{i}"] = len(self.index)
            blocks.append(lib.rows)
        m = sp.vstack(blocks).tocsr()
        self.indptr, self.indices, self.nvox = m.indptr, m.indices, m.shape[1]
        self.prop = np.diff(m.indptr) / self.nvox

    def vox(self, k):
        return self.indices[self.indptr[k]:self.indptr[k + 1]]


class State:
    """A current map (set of rows) with fast evaluation of proposed changes."""

    def __init__(self, bank: RowBank, rows, ref=None):
        self.b, self.ref = bank, ref
        self.rows = set(rows)
        self.count = np.zeros(bank.nvox, np.int32)
        for k in self.rows:
            self.count[bank.vox(k)] += 1
        if ref is not None:
            self.rm, self.rv = ref.mean(), ref.var()
        self._refresh()

    def _refresh(self):
        # rebuilt from scratch: dividing out many experiments in sequence loses accuracy in the far tail
        self.pmf = pb_tree(self.b.prop[sorted(self.rows)])
        self.z = ztable(self.pmf)
        n = len(self.pmf)
        self.H = np.bincount(self.count, minlength=n).astype(float)
        if self.ref is not None:
            self.R = np.bincount(self.count, weights=self.ref, minlength=n)

    def zmap(self):
        return self.z[self.count]

    def r2_ref(self):
        N = self.b.nvox
        m = self.H @ self.z / N
        v = self.H @ self.z**2 / N - m * m
        c = self.R @ self.z / N - m * self.rm
        return 0.0 if v <= 1e-12 else c * c / (v * self.rv)

    def _delta(self, add, drop):
        if len(add) + len(drop) == 1:
            k = (list(add) or list(drop))[0]
            v = self.b.vox(k)
            return v, np.full(len(v), 1 if add else -1)
        idx = np.concatenate([self.b.vox(k) for k in (*add, *drop)] or [np.zeros(0, int)])
        sg = np.concatenate([np.full(len(self.b.vox(k)), s) for ks, s in ((add, 1), (drop, -1)) for k in ks]
                            or [np.zeros(0, int)])
        u, inv = np.unique(idx, return_inverse=True)
        return u, np.bincount(inv, weights=sg).astype(int)

    def newpmf(self, add, drop):
        p = self.pmf
        for k in drop:
            p = pb_remove(p, self.b.prop[k])
        for k in add:
            p = pb_add(p, self.b.prop[k])
        return p

    def what_if(self, add=(), drop=(), want_ref=False):
        """r2(map now, map after change) and, if asked, r2(map after change, reference)."""
        add = [k for k in add if k not in self.rows]
        drop = [k for k in drop if k in self.rows]
        if not add and not drop:
            return 1.0, (self.r2_ref() if want_ref else None)
        z1 = ztable(self.newpmf(add, drop))
        L = max(len(z1), len(self.z))
        z1p = np.pad(z1, (0, L - len(z1)))
        z0p = np.pad(self.z, (0, L - len(self.z)))
        v, d = self._delta(add, drop)
        c0 = self.count[v]
        off = -d.min() if len(d) else 0
        W = (d.max() + off + 1) if len(d) else 1
        code = c0 * W + (d + off)
        J = np.bincount(code)
        nz = np.flatnonzero(J)
        jc, jn = nz // W, J[nz].astype(float)
        jnew = jc + (nz % W) - off
        H0 = np.pad(self.H, (0, L - len(self.H)))
        Hu = H0 - np.bincount(jc, weights=jn, minlength=L)      # untouched voxels by count
        N = self.b.nvox
        a, b = z0p[jc], z1p[jnew]
        m0 = (H0 @ z0p) / N; v0 = (H0 @ z0p**2) / N - m0 * m0
        m1 = (Hu @ z1p + jn @ b) / N; v1 = (Hu @ z1p**2 + jn @ b**2) / N - m1 * m1
        cv = (Hu @ (z0p * z1p) + jn @ (a * b)) / N - m0 * m1
        self_r2 = cv * cv / (v0 * v1) if v0 > 1e-12 and v1 > 1e-12 else 0.0
        ref_r2 = None
        if want_ref:
            Rt = np.bincount(code, weights=self.ref[v])[nz]
            Ru = np.pad(self.R, (0, L - len(self.R))) - np.bincount(jc, weights=Rt, minlength=L)
            c1 = (Ru @ z1p + Rt @ b) / N - m1 * self.rm
            ref_r2 = c1 * c1 / (v1 * self.rv) if v1 > 1e-12 else 0.0
        return self_r2, ref_r2

    def apply(self, add=(), drop=(), refresh=True):
        add = [k for k in add if k not in self.rows]
        drop = [k for k in drop if k in self.rows]
        for k in add:
            self.count[self.b.vox(k)] += 1; self.rows.add(k)
        for k in drop:
            self.count[self.b.vox(k)] -= 1; self.rows.discard(k)
        if refresh and (add or drop):
            self._refresh()

    def copy(self):
        s = object.__new__(State)
        s.__dict__.update(self.__dict__)
        s.rows, s.count = set(self.rows), self.count.copy()
        return s
