"""Sanity: (a) matches against the lab's saved ones (older matching policy); (b) fast what-if equals a full refit; (c) r2 before audit equals the lab's saved maps."""
import json, pickle, csv, sys, time
import numpy as np, scipy.sparse as sp
import auditlib as al, fastmkda as fm
from common_load import load_target, load_run
rng = np.random.default_rng(0)
print("(a) lab matches")
for p, r in al.INITIAL.items():
    f = al.ROOT / f"projects/{p}/{r}/reports/match_results_overall.json"
    if not f.exists(): continue
    m = json.loads(f.read_text()); lab = {e["best_auto_analysis_id"]: e["manual_analysis_id"] for d in m["pmids"].values() for e in d["manual_analyses"] if e["match_status"] in ("accepted", "uncertain")}
    mine = {k: v[0] for k, v in pickle.load(open(al.BET / f"work/dec_{p}__{r}.pkl", "rb"))["match"].items()}
    both = set(lab) & set(mine)
    print(f"  {p} lab {len(lab)} mine {len(mine)} shared {len(both)} same expert analysis {sum(lab[k]==mine[k] for k in both)}")
print("(b,c)")
err = []
for p, r in al.INITIAL.items():
    run = load_run(p, r)
    if run is None: print("  no lib yet", p); continue
    saved = {x['manual_annotation']: float(x['r2']) for x in csv.DictReader(open(al.ROOT / 'reports/tier_progression.csv')) if (x['project'], x['run'], x['family']) == (p, r, 'canonical')}
    for g, c in run["dec"]["pairs"]:
        t = load_target(run, g, c); st = t["state"]
        r0 = st.r2_ref(); r0b = fm.r2(st.zmap(), t["ref"])
        for _ in range(3):
            rows = sorted(st.rows); drop = list(rng.choice(rows, min(2, len(rows) - 1), replace=False)); add = [int(rng.integers(len(run["bank"].prop)))]
            s2, rr = st.what_if(add, drop, True)
            q = al.State(run["bank"], (st.rows | set(add)) - set(map(int, drop)), t["ref"])
            err.append((abs(s2 - fm.r2(st.zmap(), q.zmap())), abs(rr - q.r2_ref())))
        print(f"  {p} {c}: n={len(st.rows)} r2={r0:.4f} (direct {r0b:.4f}) lab tier_progression.csv {saved.get(g, float('nan')):.4f}")
print("max |what-if - refit|: self r2 %.2e, ref r2 %.2e over %d" % (*np.max(err, 0), len(err)))

# (d) after a long chain of applied changes, the state still equals a fresh fit
run = load_run("decision_making", "v1"); t = load_target(run, "perceptual_dm_july2019", "perceptual_dm"); st = t["state"]
for it in t["items"].values(): st.apply(it["truth"] - it["cur"], it["cur"] - it["truth"])
fresh = al.State(run["bank"], st.rows, t["ref"]); lab = fm.fit_rows(__import__("scipy.sparse", fromlist=["x"]).csr_matrix((np.ones(sum(len(run["bank"].vox(k)) for k in st.rows)), np.concatenate([run["bank"].vox(k) for k in sorted(st.rows)]), np.cumsum([0] + [len(run["bank"].vox(k)) for k in sorted(st.rows)])), shape=(len(st.rows), run["bank"].nvox)))
print("(d) chain %.6f fresh %.6f fastmkda %.6f" % (st.r2_ref(), fresh.r2_ref(), fm.r2(lab.z, t["ref"])))
