"""How much more alike are foci from the same people? For each pair of contrasts (A,B) in one target: share of A's foci with a B focus
within 10 mm, against the same A versus other-lab contrasts with a similar number of foci. kappa = (hit - base) / (1 - base).
Categories: same paper same people; same paper different people; cross-paper pairs by adjudicated verdict; other labs."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from nimare.utils import tal2mni
ROOT = Path(__file__).resolve().parents[1]; N = Path("/home/user/neurometabench/data"); T = pd.read_csv(N / "selected_targets.csv"); rng = np.random.default_rng(0)
W = pd.read_csv(ROOT / "tables/within_paper_groups.csv", dtype=str); SG = dict(zip(zip(W.project, W.analysis_id), W.strict_group))
vp = ROOT / "work/pairs/adjudicated_study_pairs.csv"; V = {}
if vp.exists():
    for r in pd.read_csv(vp, dtype=str).itertuples(): V[(r.project, *sorted((r.study_a, r.study_b)))] = r.verdict if r.verdict not in ("same", "partial") else f"{r.verdict}_{r.confidence}"
cand = pd.read_csv(ROOT / "work/candidates_all.csv", dtype=str); lab = {(r.project, *sorted((r.entry_a, r.entry_b))) for r in cand.itertuples()}  # any shared author
# same paper, clearly separate groups doing the same task (hand-checked; excludes pooled groups, comparisons that share a group, repeat sessions)
CLEAN = set("18976696 23723089 23825408 15701234 23574585 23372641 17627851 17566768 18358744 21952129 22332246 18439411 20877644 25277841 29330483 20571434 16983390 28242678 23392532 30646331".split())
COPY = {tuple(x) for x in json.loads((ROOT / "work/pairs/third_read.json").read_text())["found_by_coordinates"]}  # overlap found through the coordinates themselves; ids kept out of the public folder
ORD = {"social": "all_merged", "cue_reactivity": "1_reward_neutral_2020_wbonly", "problem_solving": "global_calculationandvisuospatialandword_mni_final", "executive_function": "all", "emotion_regulation_2022": "reappraisal", "decision_making": None, "vbm_of_substance_use": "all_drug_classes", "vbm_of_ptsd": "nonptsdgtptsd_merged", "dementia": "all"}
rows = []
for pr in sorted(set(T.project)):
    ss = json.loads((N / f"nimads/{pr}/merged/nimads_studyset.json").read_text()); an = json.loads((N / f"nimads/{pr}/merged/nimads_annotation.json").read_text()); an = an[0] if isinstance(an, list) else an
    note = {n["analysis"]: n["note"] for n in an["notes"]}
    for tg in ([ORD[pr]] if ORD[pr] else T[T.project == pr].target.tolist()):  # one inclusive target per review; decision making has three disjoint ones
        A = []
        for s in ss["studies"]:
            for a in s["analyses"]:
                if note.get(a["id"], {}).get(tg) and a["points"]:
                    x = np.array([p["coordinates"] for p in a["points"]], float)
                    if (a["points"][0].get("space") or "MNI").upper().startswith("TAL"): x = tal2mni(x)
                    if len(x) >= 3: A.append((s["id"], a["id"], x, cKDTree(x)))
        n = np.array([len(a[2]) for a in A]); hit = np.zeros((len(A), len(A)))
        for j, b in enumerate(A):
            allx = np.vstack([a[2] for a in A]); d, _ = b[3].query(allx, distance_upper_bound=10); h = np.isfinite(d); hit[:, j] = np.add.reduceat(h, np.r_[0, np.cumsum(n)[:-1]]) / n
        for i in range(len(A)):
            other = np.array([A[j][0] != A[i][0] and (pr, *sorted((A[i][0], A[j][0]))) not in lab for j in range(len(A))])
            for j in range(len(A)):
                if i == j: continue
                si, sj = A[i][0], A[j][0]; key = (pr, *sorted((si, sj)))
                if si == sj: cat = "same_paper_same_people" if SG[(pr, A[i][1])] == SG[(pr, A[j][1])] else "same_paper_different_people_clean" if si in CLEAN else "same_paper_different_people_unclear"
                elif key in V: cat = "cross_" + V[key] + ("_found_by_coordinates" if key in COPY else "")
                elif key in lab: cat = "cross_shared_author_unjudged"
                elif rng.random() < 2000 / len(A) ** 2: cat = "other_lab"
                else: continue
                near = other & (np.abs(np.log(n / n[j])) < .3); near[j] = False
                if near.sum() < 5: near = other & (np.abs(np.log(n / n[j])) < .7); near[j] = False
                if near.sum() < 3: continue
                rows.append(dict(project=pr, target=tg, study_a=si, study_b=sj, a=A[i][1], b=A[j][1], cat=cat, n_a=n[i], n_b=n[j], hit=hit[i, j], base=hit[i, near].mean()))
d = pd.DataFrame(rows); d.to_csv(ROOT / "work/similarity_pairs.csv", index=False)
def kappa(g): return (g.hit.mean() - g.base.mean()) / (1 - g.base.mean())
out = []
for c, g in d.groupby("cat"):
    g = g.assign(unit=[x if x == y else "+".join(sorted((x, y))) for x, y in zip(g.study_a, g.study_b)]); u = g.groupby("unit").agg(hit=("hit", "mean"), base=("base", "mean"))  # one vote per paper or paper pair
    b = [kappa(u.sample(len(u), replace=True, random_state=s)) for s in range(1000)]
    out.append(dict(category=c, units=len(u), contrast_pairs=len(g), hit=u.hit.mean(), baseline=u.base.mean(), kappa=kappa(u), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
o = pd.DataFrame(out); o.to_csv(ROOT / "tables/focus_similarity.csv", index=False); print(o.round(3).to_string())
