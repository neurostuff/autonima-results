"""The same score for other arms: earlier configuration tiers (initial, untuned) and the lab's search-only
baselines (targeted search; the broad one for emotion regulation `maintain`, which has no targeted arm).
Refit r2 of each baseline is checked against the lab's own table."""
import csv, glob, sys
import numpy as np, pandas as pd
import core as c

T = list(csv.DictReader(open(c.BET / "tables/targets.csv")))
pub = {}
for f in glob.glob(str(c.ROOT / "projects/*/reports/baseline_vs_autonima.csv")):
    for r in csv.DictReader(open(f)): pub[r["project"], r["manual_annotation"], r["arm"]] = float(r["r2"])
out_f = c.BET / f"work/arms_{'_'.join(sys.argv[1:])}.csv"; out = []
for i, r in enumerate(T):
    p, t = r["project"], r["target"]
    E = c.Papers(c.gold(p)[0], c.expert_papers(p, t))
    arms = {}
    for tier in ("initial", "untuned", "benchmark_tuned"):
        if tier in sys.argv[1:]:
            run = c.tier_run(p, tier)
            if run: arms[tier] = (run, r["column"])
    if "baseline" in sys.argv[1:]:
        arms["baseline"] = ("baselines/all_reappraisal" if t == "maintain" else f"baselines/{t}", "all_analyses")
    for arm, (run, col) in arms.items():
        d = c.run_papers(p, run, col)
        if len(d) < 3: print("skip", p, t, arm, run, len(d)); continue
        P = c.Papers(c.pipeline(p, run)[0], d)
        s = c.score(E, P, c.PY_SEED + i, G=12, n_split=60, n_jk=15)
        chk = pub.get((p, t, "baseline_broad" if t == "maintain" else "baseline_sub")) if arm == "baseline" else None
        out.append(dict(project=p, target=t, arm=arm, run=run, r2_lab=chk, **s))
        print(p[:12], t[:20].ljust(20), arm.ljust(10), run[:24].ljust(24), "n2 %d k %d | r2 %.3f (lab %s) C %.3f NP %.2f | truth %.2f vs expert %.2f" % (s["n_other"], s["shared"], s["r2_obs"], chk, s["C"], s["NP"], s["to_truth"], s["expert_to_truth"]), flush=True)
        pd.DataFrame(out).round(5).to_csv(out_f, index=False)
