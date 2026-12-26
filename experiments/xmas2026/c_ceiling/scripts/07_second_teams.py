"""Real second expert teams: other published meta-analyses of (nearly) the same question, in neurometabench/raw.

For each pair: papers shared (first author + year, reviewed against coordinates), r2 with the benchmark map, the
ceiling at that pair's own k and a, and NP; next to the pipeline's NP on the same target."""
import csv, json, re, sys
import numpy as np, pandas as pd
import core as c, fastmkda as fm
from nimare.utils import tal2mni

RAW = c.NMB / "raw/meta-datasets"
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def sleuth(path):
    """[(header text, [[x,y,z],...])], tal/mni"""
    txt = path.read_bytes().decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")
    space, blocks, head, pts = None, [], [], []
    for line in txt.split("\n"):
        line = line.strip()
        if line.startswith("//"):
            m = re.match(r"//\s*Reference\s*=\s*(\w+)", line)
            if m: space = m.group(1); continue
            if pts: blocks.append((" ".join(head), pts)); head, pts = [], []
            if not re.match(r"//\s*Subjects", line): head.append(line.strip("/ ").strip())
        elif re.fullmatch(rf"{NUM}\s+{NUM}\s+{NUM}", line):
            pts.append([float(v) for v in line.split()])
        elif line: raise ValueError(repr(line))
    if pts: blocks.append((" ".join(head), pts))
    sp = "TAL" if space.lower().startswith("tal") else "MNI"
    return [(h, [(sp, q) for q in p]) for h, p in blocks]


def mni(points):
    """[(space, xyz)] -> n x 3 array in MNI (NiMARE's transform), one point at a time (3 x 3 inputs are ambiguous)."""
    return np.array([tal2mni(np.array([q])).ravel() if sp == "TAL" else q for sp, q in points], float)


def key(h):
    """first-author surname + year"""
    h = re.sub(r"^\(\d+\)\s*", "", h); y = re.search(r"((?:19|20)\d{2})\s*([a-c]?)", h) or re.search(r"(in press|in submission)()", h)
    s = re.split(r"[\s,]", h)[0].lower()
    if s in ("van", "de"): s = h.split()[1].lower() if s == "van" and not h.split()[1][0].isdigit() else s
    s = {"drfel": "doerfel", "macrae": "mcrae"}.get(re.sub(r"[^a-z]", "", s), s)   # umlaut lost in the file; spelling
    return re.sub(r"[^a-z]", "", s), (y.group(1) + y.group(2)) if y else ""


owen = [(key(h), h, p) for h, p in sleuth(next((RAW / "20. n-Back - Owen").glob("*.txt")))]
# continuation blocks inherit nothing: every Owen block starts with its own reference line
suth = [(key(h), h, p) for h, p in sleuth(next((RAW / "14. Nicotine Use - Sutherland").glob("*.txt")))]
er = [(key(h), h, p) for h, p in sleuth(RAW / "6. Emotion Regulation - Morawetz/ALL.txt")]


def er_pick(goal, contrasts):
    out = []
    for k, h, p in er:
        toks = h.split(":", 1)[1].split()
        if goal in toks and toks[0] in contrasts: out.append((k, h, p))
    return out


reg = {"task>emotion", "task>baseline", "task>task"}
pairs = {
    "owen2005_nback": ("executive_function", "working_memory", owen),
    "sutherland2016_smoking": ("vbm_of_substance_use", "nicotine", suth),
    "morawetz2020_decrease": ("emotion_regulation_2022", "decrease", er_pick("decr", reg)),
    "morawetz2020_increase": ("emotion_regulation_2022", "increase", er_pick("incr", reg)),
    "morawetz2020_maintain": ("emotion_regulation_2022", "maintain", er_pick("maintain", {"emotion>baseline", "emotion>task"})),
}
MATCH = c.BET / "tables/second_team_paper_matches.csv"
rows, second = [], {}
for name, (p, t, blocks) in pairs.items():
    lib, a2s, _, nm = c.gold(p); E = c.expert_papers(p, t)
    ss = c._load(c.NMB / f"data/nimads/{p}/merged/nimads_studyset.json")
    al = c.aliases(); pts = {}
    for s in ss["studies"]:
        s_ = al.get((p, str(s["id"])), str(s["id"]))
        if s_ in E: pts[s_] = (s["name"], mni([(q["space"], q["coordinates"]) for a in s["analyses"] for q in a["points"]]))
    papers = {}
    for k, h, q in blocks: papers.setdefault(k, []).append((h, q))
    second[name] = {}
    for k, bl in papers.items():
        mine = mni([x for _, q in bl for x in q]); best = max(((float((np.linalg.norm(mine[:, None] - v[None], axis=2).min(1) <= 3).mean()), s) for s, (_, v) in pts.items()))
        named = [s for s, (n, _) in pts.items() if key(n)[0] == k[0] and k[1][:4].isdigit() and key(n)[1][:4].isdigit() and abs(int(key(n)[1][:4]) - int(k[1][:4])) <= 1]
        exact = [s for s in named if key(pts[s][0])[1][:4] == k[1][:4]] or named
        m = ""
        if len(exact) == 1: m, how = exact[0], "name"
        elif best[0] >= 0.7 and (key(pts[best[1]][0])[0][:4] == k[0][:4] or len(mine) >= 5): m, how = best[1], "coordinates"
        else: how = ""
        if len(exact) > 1 and best[1] in exact and best[0] >= 0.5: m, how = best[1], "name+coordinates"
        rows.append(dict(pair=name, matched=m, how=how, second_paper=" ".join(k), n_exp=len(bl), n_foci=len(mine), by_name="|".join(f"{s}:{pts[s][0]}" for s in named),
                         best_coord_share=round(best[0], 2), best_coord=f"{best[1]}:{pts[best[1]][0]}"))
        second[name].setdefault(m or "second:" + " ".join(k), []).extend(q for _, q in bl)
d = pd.DataFrame(rows); d.to_csv(MATCH, index=False)
if "--candidates" in sys.argv:
    for r in d.itertuples():
        if r.how != "name" or r.best_coord_share < .7: print(r.pair, "|", r.second_paper, r.n_foci, "|", r.matched, r.how, "|", r.by_name, "|", r.best_coord_share, r.best_coord)
    sys.exit()

out = []
best = {(r["project"], r["target"]): r for r in csv.DictReader(open(c.BET / "tables/targets.csv"))}
for i, (name, (p, t, _)) in enumerate(pairs.items()):
    ss = {"id": name, "name": name, "studies": []}; ids = {}
    for n, (paper, exps) in enumerate(second[name].items()):
        sid = f"s{n}"; an = []
        for j, q in enumerate(exps):
            aid = f"{sid}_{j}"; ids.setdefault(paper, []).append(aid)
            an.append(dict(id=aid, name=aid, conditions=[], weights=[], images=[], points=[dict(space=sp, coordinates=list(x), kind=None, values=[]) for sp, x in q]))
        ss["studies"].append(dict(id=sid, name=paper, authors="", publication="", metadata={}, analyses=an))
    lib = fm.MapLibrary.build(ss, c.BET / f"work/second_{name}.npz")
    H2 = c.Papers(lib, ids); E = c.Papers(c.gold(p)[0], c.expert_papers(p, t)); b = best[p, t]
    P = c.Papers(c.pipeline(p, b["run"])[0], c.run_papers(p, b["run"], b["column"]))
    a = c.score(E, H2, c.PY_SEED + i); q = c.score(E, P, c.PY_SEED + i)
    pp = c.score(H2, P, c.PY_SEED + i)      # the pipeline against the SECOND team's map
    def coding(X, Y):      # same papers, two codings: r2 of the maps of the shared papers only
        sh_ = [x for x in X.keys if x in set(Y.keys)]
        return c.corr(c.zsub(X, [X.keys.index(x) for x in sh_]), c.zsub(Y, [Y.keys.index(x) for x in sh_])) ** 2
    a["r2_same_papers"], q["r2_same_papers"], pp["r2_same_papers"] = coding(E, H2), coding(E, P), coding(H2, P)
    out.append(dict(pair=name, project=p, target=t, comparison="second human team vs benchmark", **a))
    out.append(dict(pair=name, project=p, target=t, comparison="pipeline vs benchmark", **q))
    out.append(dict(pair=name, project=p, target=t, comparison="pipeline vs second human team", **pp))
    for r in out[-3:]: print(name.ljust(24), r["comparison"].ljust(32), "nE %d n2 %d k %d a %d | r2 %.3f ceiling %.3f NP %.2f (se %.2f) | same papers r2 %.2f | to truth %.2f" % (r["n_expert"], r["n_other"], r["shared"], r["added"], r["r2_obs"], r["C"], r["NP"], r["se_logNP"], r["r2_same_papers"], r["to_truth"]), flush=True)
pd.DataFrame(out).round(4).to_csv(c.BET / "tables/second_teams.csv", index=False)
