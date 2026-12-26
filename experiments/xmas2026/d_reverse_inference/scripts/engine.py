"""Bayes factors for (location, concept) from the Neurosynth v7 coordinate record.
BF = P(peak within r mm of the location | concept) / P(same | not concept).
A location is a set of points (own peaks, or atlas grey-matter grid points); a study's activation is the fraction of the
points it has a peak near, i.e. the probability of activation at a point drawn at random from the location.
Each probability is shrunk toward the location base rate with M0 pseudo-studies."""
import csv, os
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.spatial import cKDTree
from nimare.utils import tal2mni
HERE = Path(__file__).resolve().parent
NS = os.environ.get('NEUROSYNTH_DATA') or next((str(p) for p in (Path.home()/'neurosynth-data', Path('/home/user/neurosynth-data')) if p.exists()), '')
if not Path(NS or '/nonexistent').exists(): raise SystemExit('Set NEUROSYNTH_DATA to a clone of https://github.com/neurosynth/neurosynth-data')
V = f'{NS}/data-neurosynth_version-7_'; M0 = 10.0; R = 8.0
class Corpus:
    def __init__(s, tags='terms', space_fix=True):
        m = pd.read_table(V+'metadata.tsv.gz'); c = pd.read_table(V+'coordinates.tsv.gz'); s.meta = m; s.ids = m.id.astype(str).values
        s.idx = {p: i for i, p in enumerate(s.ids)}; s.n = len(m); s.year = pd.to_numeric(m.year, errors='coerce').values
        s.study = c.id.astype(str).map(s.idx).values; xyz = c[['x','y','z']].values.astype(float)
        tal = (m.space.values == 'TAL')[s.study]
        if space_fix: xyz[tal] = tal2mni(xyz[tal])
        s.xyz = xyz; s.tree = cKDTree(xyz); s.npk = np.bincount(s.study, minlength=s.n)
        con = list(csv.DictReader(open(HERE/'concepts.tsv'), delimiter='\t')); s.con = [r['concept'] for r in con]; s.dom = {r['concept']: r['domain'] for r in con}
        s.gloss = {r['concept']: r['gloss'] for r in con}; s.ci = {k: i for i, k in enumerate(s.con)}
        voc = [l.rstrip('\r\n') for l in open(V+'vocab-terms_vocabulary.txt')]; vi = {v: i for i, v in enumerate(voc)}
        F = sp.load_npz(V+'vocab-terms_source-abstract_type-tfidf_features.npz').tocsc(); T = np.zeros((s.n, len(con)), bool)
        for j, r in enumerate(con):
            for t in r['terms'].split('|'): T[:, j] |= F[:, vi[t]].toarray().ravel() > 0.001
        s.T = T
        if tags == 'topics': s._topics()
    def _topics(s, k=200):
        """best-matching LDA topic for each concept, chosen from text only (phi between tags), never from coordinates"""
        L = sp.load_npz(V+f'vocab-LDA{k}_source-abstract_type-weight_features.npz').toarray() > 0.05
        T = s.T.astype(float); L = L.astype(float); n = s.n
        a = T.T@L; pt, pl = T.sum(0), L.sum(0); phi = (n*a-np.outer(pt, pl))/np.sqrt(np.outer(pt*(n-pt), pl*(n-pl))+1e-9)
        s.topic = phi.argmax(1); s.phi = phi.max(1); s.T = L[:, s.topic].astype(bool)
    def act(s, pts, r=R):
        """study vector: fraction of points with >=1 peak within r"""
        pts = np.atleast_2d(np.asarray(pts, float)); v = np.zeros(s.n)
        for h in s.tree.query_ball_point(pts, r): 
            if h: v[np.unique(s.study[h])] += 1
        return v/len(pts)
    def bf(s, v, keep=None, T=None, m0=M0):
        """v: study activation vector -> BF for every concept (array), base rate, n studies per concept"""
        T = s.T if T is None else T
        if keep is None: keep = np.ones(s.n, bool)
        t = T[keep].astype(float); a = v[keep]; p0 = a.mean(); nT = t.sum(0); kT = a@t; n = len(a); kN = a.sum()-kT; nN = n-nT
        p0s = max(p0, 1e-4); return ((kT+m0*p0s)/(nT+m0))/((kN+m0*p0s)/(nN+m0)), p0, nT
    def bf_se(s, v, keep=None, T=None):
        """standard error of log BF (delta method on study-level activation)"""
        T = s.T if T is None else T
        if keep is None: keep = np.ones(s.n, bool)
        t = T[keep].astype(float); a = v[keep]; n = len(a); nT = t.sum(0); nN = n-nT; p0 = max(a.mean(), 1e-4)
        def m(k, k2, nn): 
            p = (k+M0*p0)/(nn+M0); return p, np.maximum(k2/np.maximum(nn, 1)-(k/np.maximum(nn, 1))**2, p0*1e-2)
        k, k2 = a@t, (a*a)@t; pT, vT = m(k, k2, nT); pN, vN = m(a.sum()-k, (a*a).sum()-k2, nN)
        return np.sqrt(vT/(nT+M0)/pT**2+vN/(nN+M0)/pN**2)
    def verdict(s, b, se):
        """b, se: arrays over all concepts at one location -> array of verdicts (rule fixed in PREDICTION.md)"""
        lo = np.exp(np.log(b)-1.96*se); rank = (-b).argsort().argsort()+1; top = rank <= np.ceil(.10*len(b))
        return np.where(lo <= 1, 'NOT SUPPORTED', np.where((b >= 2)&top, 'SUPPORTED', 'WEAK'))
    def tool_verdict(s, b, se):
        """linter verdicts: adds a specificity test to verdict(). A rival is a process from another domain that scores at least as high."""
        v = s.verdict(b, se); d = np.array([s.dom[c] for c in s.con]); riv = np.array([(b[d != d[i]] >= b[i]).any() for i in range(len(b))])
        return np.where(v == 'NOT SUPPORTED', v, np.where(riv, 'NOT SPECIFIC', v))
    def bf_strat(s, v, keep=None, q=8):
        """Mantel-Haenszel risk ratio across strata of peaks per study (removes reporting-volume confounding)"""
        if keep is None: keep = np.ones(s.n, bool)
        ed = np.quantile(s.npk[keep], np.linspace(0, 1, q+1)[1:-1]); st = np.digitize(s.npk, ed); num = den = 0
        for g in range(q):
            k = keep & (st == g); t = s.T[k].astype(float); a = v[k]; n1 = t.sum(0); n = k.sum(); n0 = n-n1; a1 = a@t; a0 = a.sum()-a1; p = a.mean()
            num = num + (a1+M0/q*p)*n0/n; den = den + (a0+M0/q*p)*n1/n
        return num/np.maximum(den, 1e-9)
