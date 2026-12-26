"""Unplanned addition, 2026-12-26: does merging contrasts by paper change the lab's pipeline-vs-expert score?

Refits the expert map, the best pipeline map and the search-only baseline for the 27 scored targets, once with
every contrast as its own experiment (as published) and once with one experiment per paper, and compares r2 (raw z)
and Dice (FDR z > 1.96). Writes tables/benchmark_merged.csv. Needs the libraries cached in common/work.
"""
import csv, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "c_ceiling/scripts"))
import core as c, fastmkda as fm  # noqa: E402


def fits(lib, papers):
    ids = [a for p in papers.values() for a in p]
    own = {a: p for p, x in papers.items() for a in x}
    return lib.fit(ids), lib.fit(ids, groups=own)


rows = []
for p, t in c.targets():
    col = c.mapping(p)[t]
    E, P = c.expert_papers(p, t), c.run_papers(p, c.best_run(p), col)
    e = fits(c.gold(p)[0], E)
    a = fits(c.pipeline(p, c.best_run(p))[0], P)
    row = dict(project=p, target=t, expert_contrasts=e[0].n, expert_papers=e[1].n, pipeline_contrasts=a[0].n, pipeline_papers=a[1].n)
    assert e[1].n == len(E) and a[1].n == len(P)
    base = "baselines/all_reappraisal" if t == "maintain" else f"baselines/{t}"  # as in c_ceiling/scripts/08_arms.py
    b = fits(c.pipeline(p, base)[0], c.run_papers(p, base, "all_analyses"))
    for tag, i in (("separate", 0), ("merged", 1)):
        row[f"r2_{tag}"] = round(fm.r2(e[i].z, a[i].z), 4)
        row[f"dice_{tag}"] = round(fm.dice(e[i].z_fdr, a[i].z_fdr), 4)
        row[f"r2_baseline_{tag}"] = round(fm.r2(e[i].z, b[i].z), 4)
        row[f"expert_sig_{tag}"] = int((e[i].z_fdr > 1.96).sum())
        row[f"pipeline_sig_{tag}"] = int((a[i].z_fdr > 1.96).sum())
    rows.append(row)
with open(HERE.parent / "tables/benchmark_merged.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

g = lambda k, R=rows: np.array([float(r[k]) for r in R])
proj = sorted({r["project"] for r in rows}); rng = np.random.default_rng(20261225)
def boot(fn, n=5000):
    by = {p: [r for r in rows if r["project"] == p] for p in proj}
    v = [fn([r for p in rng.choice(proj, len(proj)) for r in by[p]]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5]).round(3)
print("targets", len(rows))
for m in ("r2", "dice", "r2_baseline"):
    d = lambda R, m=m: np.nanmean(g(f"{m}_merged", R) - g(f"{m}_separate", R))  # Dice is undefined when both maps are empty
    print(m, "separate %.3f merged %.3f diff %+.3f" % (*[g(f"{m}_{k}")[~np.isnan(g(f"{m}_merged"))].mean() for k in ("separate", "merged")], d(rows)), boot(d))
B = rows
for tag in ("separate", "merged"):
    print(tag, "pipeline minus baseline r2 %.3f, beats baseline in %d of %d" % ((g(f"r2_{tag}", B) - g(f"r2_baseline_{tag}", B)).mean(), (g(f"r2_{tag}", B) > g(f"r2_baseline_{tag}", B)).sum(), len(B)))
for who in ("expert", "pipeline"):
    s, m = g(f"{who}_sig_separate"), g(f"{who}_sig_merged"); ok = s > 0
    print(who, "contrasts per paper, median %.2f" % np.median(g(f"{who}_contrasts") / g(f"{who}_papers")), "| significant voxels kept after merging, median %.0f%%" % (100 * np.median(m[ok] / s[ok])), "| maps left empty", int((m[ok] == 0).sum()), "of", int(ok.sum()))
