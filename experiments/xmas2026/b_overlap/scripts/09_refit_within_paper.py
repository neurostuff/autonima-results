"""Refit all 35 targets three ways: every contrast its own experiment (as published), contrasts of the same people merged (strict),
one experiment per paper. Null: the same group sizes, but contrasts drawn at random across papers."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT.parent / "common")); import fastmkda as f
import warnings; from ovlib import compare; warnings.filterwarnings("ignore")
N = Path("/home/user/neurometabench/data"); t = pd.read_csv(N / "selected_targets.csv"); W = pd.read_csv(ROOT / "tables/within_paper_groups.csv", dtype=str)
rng = np.random.default_rng(1); D = int(sys.argv[1]) if len(sys.argv) > 1 else 200; out = []
for pr in sorted(set(t.project)):
    lib = f.MapLibrary.build(f.load_json(N / f"nimads/{pr}/merged/nimads_studyset.json"), ROOT.parent / f"common/work/gold_{pr}.npz")
    an = f.load_json(N / f"nimads/{pr}/merged/nimads_annotation.json"); w = W[W.project == pr]; S = dict(zip(w.analysis_id, w.strict_group)); P = dict(zip(w.analysis_id, w.paper_group))
    for tg in t[t.project == pr].target:
        t0 = time.time(); ids = lib.valid(f.load_annotation_ids(an, tg)); a = lib.fit(ids); row = dict(project=pr, target=tg, k_analyses=len(ids), k_same_people=len({S[i] for i in ids}), k_papers=len({P[i] for i in ids}), sig_vox=int((a.z_fdr > f.Z_THR).sum()))
        for nm, G in (("strict", S), ("paper", P)):
            m = lib.fit(ids, G); row |= {f"r2_{nm}": f.r2(a.z, m.z), f"dice_{nm}": f.dice(a.z_fdr, m.z_fdr), f"sig_{nm}": int((m.z_fdr > f.Z_THR).sum()), f"lost_{nm}": int(((a.z_fdr > f.Z_THR) & ~(m.z_fdr > f.Z_THR)).sum()), f"gained_{nm}": int((~(a.z_fdr > f.Z_THR) & (m.z_fdr > f.Z_THR)).sum())} | {f"{k}_{nm}": v for k, v in compare(a, m).items() if k.startswith("clusters")}
        lab = np.array([P[i] for i in ids]); nr, ns, nd = [], [], []
        if row["k_papers"] < row["k_analyses"]:
            for _ in range(D):
                q = f.MapLibrary.fit(lib, ids, dict(zip(ids, rng.permutation(lab)))); nr.append(f.r2(a.z, q.z)); ns.append((q.z_fdr > f.Z_THR).sum()); nd.append(f.dice(a.z_fdr, q.z_fdr))
            row |= dict(null_r2_p5=np.quantile(nr, .05), null_r2_med=np.median(nr), p_r2=(1 + sum(x <= row["r2_paper"] for x in nr)) / (D + 1), null_sig_med=np.median(ns), null_sig_p5=np.quantile(ns, .05), p_sig=(1 + sum(x <= row["sig_paper"] for x in ns)) / (D + 1), null_dice_med=np.nanmedian(nd))
        out.append(row); print(pr[:10], tg[:22], row["k_analyses"], row["k_same_people"], row["k_papers"], "sig", row["sig_vox"], "->", row["sig_strict"], row["sig_paper"], "r2 %.3f dice %.3f" % (row["r2_paper"], row["dice_paper"]), "null sig %.0f r2 %.3f p %.3f" % (row.get("null_sig_med", np.nan), row.get("null_r2_med", np.nan), row.get("p_sig", np.nan)), "%.0fs" % (time.time() - t0), flush=True)
        pd.DataFrame(out).to_csv(ROOT / "tables/refit_within_paper.csv", index=False)
