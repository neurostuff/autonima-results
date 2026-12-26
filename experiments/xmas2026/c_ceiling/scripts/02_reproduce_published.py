"""Check: refit every published expert/pipeline pair and compare r2 and Dice with the lab's tables."""
import csv
import numpy as np
import core as c, fastmkda as fm

pub = {(r["project"], r["manual_annotation"]): float(r["autonima"]) for r in csv.DictReader(open(c.ROOT / "reports/cross_project_best_baseline.csv"))}
dic = {}
for p in {p for p, _ in pub}:
    for r in csv.DictReader(open(c.ROOT / f"projects/{p}/reports/baseline_vs_autonima.csv")):
        if r["arm"] == "autonima":
            dic[p, r["manual_annotation"]] = (float(r["dice"]), r["autonima_run"])
rows = []
for p, t in c.targets():
    run = c.best_run(p); col = c.mapping(p)[t]
    assert dic[p, t][1] == run
    g, _, an, _ = c.gold(p); fe = g.fit(fm.load_annotation_ids(an, t))
    lib, _, pan = c.pipeline(p, run); fp = lib.fit(fm.load_annotation_ids(pan, col))
    # the by-paper matrices used everywhere else must give the same map
    zp = c.fast_z(c.Papers(lib, c.run_papers(p, run, col)).m)
    assert np.abs(zp - fp.z).max() < 1e-4
    E, P = c.expert_papers(p, t), c.run_papers(p, run, col)
    k = len(set(E) & set(P))
    rows.append(dict(project=p, target=t, run=run, column=col, n_expert=len(E), n_pipeline=len(P), shared=k, added=len(P) - k,
                     overlap_f=round(k / len(E), 4), exp_expert=fe.n, exp_pipeline=fp.n,
                     r2_published=pub[p, t], r2_refit=round(fm.r2(fe.z, fp.z), 4), dice_published=dic[p, t][0], dice_refit=round(fm.dice(fe.z_fdr, fp.z_fdr), 4),
                     expert_sig_voxels=int((fe.z_fdr > 1.96).sum()), expert_max_z=round(float(fe.z.max()), 2)))
    r = rows[-1]; print(p[:18].ljust(19), t[:26].ljust(27), r["n_expert"], r["n_pipeline"], k, r["r2_published"], r["r2_refit"], r["dice_published"], r["dice_refit"], flush=True)
with open(c.BET / "tables/targets.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
d = np.array([[r["r2_published"], r["r2_refit"], r["dice_published"], r["dice_refit"]] for r in rows])
print("n", len(rows), "max |d r2| %.4f  max |d dice| %.4f  mean published %.4f refit %.4f" % (np.abs(d[:, 0] - d[:, 1]).max(), np.abs(d[:, 2] - d[:, 3]).max(), d[:, 0].mean(), d[:, 1].mean()))
