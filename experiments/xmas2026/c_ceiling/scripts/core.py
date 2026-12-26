"""Shared loading for Bet C: targets, expert studies, pipeline runs, all keyed by paper (PMID)."""
from __future__ import annotations

import csv
import functools
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
BET = HERE.parent
ROOT = BET.parents[2]
COMMON = BET.parent / "common"
NMB = ROOT.parent / "neurometabench"
sys.path[:0] = [str(COMMON), str(ROOT / "scripts")]
import fastmkda as fm  # noqa: E402
from benchmark_exclusions import is_excluded  # noqa: E402

PY_SEED = 20261225


def targets(include_dementia: bool = False) -> list[tuple[str, str]]:
    rows = list(csv.DictReader(open(NMB / "data/selected_targets.csv")))
    out = [(r["project"], r["target"]) for r in rows if not is_excluded(r["project"], r["target"])]
    return [t for t in out if include_dementia or t[0] != "dementia"]


def mapping(project: str) -> dict[str, str]:
    d = json.loads((ROOT / f"projects/{project}/nmb_mappings.json").read_text())
    return d["annotation_mappings"]


def best_run(project: str) -> str:
    return yaml.safe_load((ROOT / "run_categories.yaml").read_text())["projects"][project]["canonical"]["best"]


def tier_run(project: str, tier: str) -> str | None:
    return yaml.safe_load((ROOT / "run_categories.yaml").read_text())["projects"][project]["canonical"].get(tier)


# ---- studysets --------------------------------------------------------------------------------
def _load(path):
    ss = json.loads(Path(path).read_text())
    return ss


@functools.lru_cache(maxsize=None)
def gold(project: str):
    """(library, {analysis: study}, annotation, {study: name})"""
    d = NMB / f"data/nimads/{project}/merged"
    ss, an = _load(d / "nimads_studyset.json"), _load(d / "nimads_annotation.json")
    lib = fm.MapLibrary.build(ss, COMMON / f"work/gold_{project}.npz")
    a2s = {str(a["id"]): str(s["id"]) for s in ss["studies"] for a in s["analyses"]}
    return lib, a2s, an, {str(s["id"]): s["name"] for s in ss["studies"]}


def run_paths(project: str, run: str) -> tuple[Path, Path]:
    """`run` is '<run>' or 'baselines/<name>'."""
    o = ROOT / f"projects/{project}/{run}/outputs"
    return o / "nimads_studyset.json", o / "nimads_annotation.json"


@functools.lru_cache(maxsize=None)
def pipeline(project: str, run: str):
    sp, ap = run_paths(project, run)
    ss, an = _load(sp), _load(ap)
    an = an[0] if isinstance(an, list) else an
    a2s = {str(a["id"]): str(s["id"]) for s in ss["studies"] for a in s["analyses"]}
    tag = run.replace("/", "__")
    cache = COMMON / f"work/run_{project}__{tag}.npz"
    ids = sorted({n["analysis"] for n in an["notes"]})
    lib = fm.MapLibrary.build(ss, cache, ids=ids) if cache.exists() or _BUILD else None
    return lib, a2s, an


_BUILD = True


# ---- expert studies whose id is not a PMID, matched to pipeline papers by script 01 -------------
@functools.lru_cache(maxsize=None)
def aliases() -> dict[tuple[str, str], str]:
    p = BET / "tables/expert_id_aliases.csv"
    if not p.exists():
        return {}
    return {(r["project"], r["expert_id"]): r["pmid"] for r in csv.DictReader(open(p)) if r["pmid"]}


def by_paper(lib, a2s, ids, project=None) -> dict[str, list[str]]:
    """{paper: [analysis ids with a valid map]}; expert ids are translated to PMIDs where known."""
    al = aliases() if project else {}
    out: dict[str, list[str]] = {}
    for i in lib.valid(ids):
        s = a2s[i]
        out.setdefault(al.get((project, s), s), []).append(i)
    return out


@functools.lru_cache(maxsize=None)
def expert_papers(project: str, target: str) -> dict[str, list[str]]:
    lib, a2s, an, _ = gold(project)
    return by_paper(lib, a2s, fm.load_annotation_ids(an, target), project)


@functools.lru_cache(maxsize=None)
def run_papers(project: str, run: str, column: str) -> dict[str, list[str]]:
    lib, a2s, an = pipeline(project, run)
    return by_paper(lib, a2s, fm.load_annotation_ids(an, column))


# ---- study-level sufficient statistics ----------------------------------------------------------
# An MKDA fit needs only the summed count map and each experiment's proportion of active voxels, so
# refits from subsets of papers are sums of per-paper rows. This class makes ~10 ms refits.
class Papers:
    """A set of papers, each one or more experiments, in one sparse matrix."""

    def __init__(self, lib, papers: dict[str, list[str]]):
        self.keys = list(papers)
        rows, owner = [], []
        for k, p in enumerate(self.keys):
            for a in papers[p]:
                rows.append(lib.index[a]); owner.append(k)
        self.m = lib.rows[rows].tocsr()
        self.owner = np.array(owner)
        self.starts = np.searchsorted(self.owner, np.arange(len(self.keys) + 1))
        self.n = len(self.keys)

    def rows_of(self, idx) -> np.ndarray:
        return np.concatenate([np.arange(self.starts[i], self.starts[i + 1]) for i in idx]) if len(idx) else np.array([], int)

    def z(self, idx, full: bool = False):
        f = fm.fit_rows(self.m[self.rows_of(np.asarray(idx, int))])
        return f if full else f.z


# ---- fast raw z (table lookup), and correlation -------------------------------------------------
from scipy.stats import norm  # noqa: E402


def fast_z(m) -> np.ndarray:
    count = np.bincount(m.indices, minlength=m.shape[1])
    pmf = fm.poisson_binomial(np.diff(m.indptr) / m.shape[1])
    tail = np.clip(np.cumsum(pmf[::-1])[::-1], np.finfo(float).tiny, 1.0)
    return np.clip(norm.isf(tail), 0, None)[count].astype(np.float32)


def corr(a, b) -> float:
    a = a - a.mean(); b = b - b.mean()
    d = float(np.dot(a, a)) * float(np.dot(b, b))
    return float(np.dot(a, b) / d ** 0.5) if d > 0 else 0.0


def model_r(theta, n1, n2, k):
    """Expected correlation of two maps of n1 and n2 papers sharing k; theta = signal var / single-paper noise var."""
    return (theta + k / (n1 * n2)) / np.sqrt((theta + 1 / n1) * (theta + 1 / n2))


def theta_from_r(r, n1, n2):
    """Invert model_r at k=0 (numerically, any n1/n2)."""
    from scipy.optimize import brentq
    r = float(np.clip(r, 1e-4, 0.9999))
    return float(np.exp(brentq(lambda t: model_r(np.exp(t), n1, n2, 0) - r, -25, 10)))


# ---- score one candidate map against one expert set, with its own ceiling --------------------------
def zsub(pap, idx):
    return fast_z(pap.m[pap.rows_of(np.asarray(idx, int))])


def half_theta(pap, perms, keep=None):
    h = pap.n // 2; rs, n1, n2 = [], [], []
    for o in perms:
        a, b = o[:h], o[h:]
        if keep is not None: a, b = a[keep[a]], b[keep[b]]
        rs.append(corr(zsub(pap, a), zsub(pap, b))); n1.append(len(a)); n2.append(len(b))
    return theta_from_r(float(np.mean(rs)), float(np.mean(n1)), float(np.mean(n2)))


def score(E: Papers, P: Papers, seed: int, G: int = 20, n_split: int = 100, n_jk: int = 30) -> dict:
    """r2, ceiling at the pair's own k and a, NP, and closeness to the expert-literature limit, with jackknife SEs."""
    rng = np.random.default_rng(seed); nE, nP = E.n, P.n
    inP, inE = set(P.keys), set(E.keys)
    S = np.array([s in inP for s in E.keys]); k = int(S.sum())
    perms = [rng.permutation(nE) for _ in range(n_split)]
    th = half_theta(E, perms)
    U = list(dict.fromkeys(E.keys + P.keys)); g = dict(zip(U, rng.permutation(len(U)) % G))
    gE, gP = np.array([g[s] for s in E.keys]), np.array([g[s] for s in P.keys])

    def one(kE, kP, theta):
        zp = zsub(P, np.where(kP)[0]); obs = corr(zsub(E, np.where(kE)[0]), zp) ** 2
        n1, n2, kk = kE.sum(), kP.sum(), int((S & kE).sum()); C = model_r(theta, n1, n2, kk) ** 2
        H = np.where(kE & ~S)[0]
        truth = max(corr(zp, zsub(E, H)) / (len(H) * theta / (1 + len(H) * theta)) ** .5, 1e-3) if len(H) >= 5 else np.nan
        return [obs, C, obs / C, truth, (n1 * theta / (1 + n1 * theta)) ** .5]
    full = one(np.ones(nE, bool), np.ones(nP, bool), th)
    jk = np.log([one(gE != h, gP != h, half_theta(E, perms[:n_jk], gE != h)) for h in range(G)])
    se = np.sqrt((G - 1) / G * ((jk - jk.mean(0)) ** 2).sum(0))
    seq = np.sqrt((G - 1) / G * (((jk[:, 3] - jk[:, 4]) - (jk[:, 3] - jk[:, 4]).mean()) ** 2).sum())
    return dict(n_expert=nE, n_other=nP, shared=k, added=nP - k, theta=th, r2_obs=full[0], C=full[1], C_k0=model_r(th, nE, nP, 0) ** 2, NP=full[2], se_logNP=se[2],
                to_truth=full[3], se_log_to_truth=se[3], expert_to_truth=full[4], se_log_truth_ratio=seq)
