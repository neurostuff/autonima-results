"""Adjudication packets: each batch file lists the papers' fact sheets once, then the pairs to judge. Primary and blind sets live apart.
Pair origin (tier, control type, expert grouping, coordinate match) is never shown to the reader, except coordinate matches as evidence."""
import json, random, itertools
from pathlib import Path
import networkx as nx, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; F = json.loads((ROOT / "work/facts.json").read_text())
proj = json.loads((ROOT / "work/proj_pmids.json").read_text()); rng = random.Random(20261225)
d = pd.read_csv(ROOT / "work/candidates_all.csv", dtype={"a": str, "b": str, "entry_a": str, "entry_b": str})
d["tier"] = 2
d.loc[((d.n_shared >= 2) & ((d.year_gap <= 8) | (d.n_shared >= 4))) | ((d.key_author > 0) & (d.year_gap <= 6)) | (d.coord > 0) | (d.cites_in_methods > 0), "tier"] = 1
d["role"] = "tier1"; d.loc[d.same_entry & (d.project == "dementia"), "role"] = "dementia_expert_merged"; d.loc[~d.same_entry & (d.tier == 2), "role"] = "tier2"
pick = d[d.role == "tier1"].copy()
s2 = d[d.role == "tier2"].sample(120, random_state=1); dm = d[d.role == "dementia_expert_merged"]
dm = pd.concat([g.sample(min(len(g), 8), random_state=1) for _, g in dm.groupby("entry_a")])  # up to 8 pairs from each expert group
have = set(zip(d.a, d.b)); neg = []
while len(neg) < 20:
    pr = rng.choice([p for p in proj if p != "vbm_of_ptsd"]); a, b = sorted(rng.sample(proj[pr], 2))
    if (a, b) not in have: neg.append(dict(project=pr, a=a, b=b, role="no_shared_author", n_shared=0, shared="", coord=0, year_gap=0, tier=3)); have.add((a, b))
P = pd.concat([pick, s2, dm, pd.DataFrame(neg)], ignore_index=True); P["pair_id"] = [f"P{i:04d}" for i in P.sample(frac=1, random_state=7).index.argsort()]
P.to_csv(ROOT / "work/pairs_to_adjudicate.csv", index=False)
coordtxt = {}
for r in pd.read_csv(ROOT / "work/pairs/coordinate_matches.csv", dtype=str).query("same_study == 'False'").itertuples():
    e = {(x["project"], x["study_id"]): x["pmids"] for x in json.loads((ROOT / "work/entry_pmids.json").read_text())}
    for a, b in itertools.product(e.get((r.project, r.study_a), []), e.get((r.project, r.study_b), [])):
        coordtxt[tuple(sorted((a, b)))] = f"{r.matched} foci identical within 1.5 mm between '{r.name_a}' ({r.n_a} foci) and '{r.name_b}' ({r.n_b} foci)"
def sheet(p, mates):
    x = F[p]; L = [f"### PMID {p} ({x['year']}{', received ' + x['received'] if x.get('received') else ''}) {x['title']}", "Authors: " + ", ".join(x["authors"][:14]) + (" ..." if len(x["authors"]) > 14 else "") + f" | {x['journal']} | {x['affiliation'][:140]}"]
    if x["grants"]: L.append("Grants: " + "; ".join(x["grants"][:6]))
    if x["gold"]: L.append("Contrasts used in the meta-analysis: " + " || ".join(x["gold"][:6]))
    if x["neurostore"]: L.append("Machine-extracted sample facts (may be wrong): " + " | ".join(x["neurostore"][:4])[:500])
    L.append("ABSTRACT: " + x["abstract"][:1900])
    c = [m for m in x["cited_mates"] if m in mates]
    if c: L.append("Cites these papers from the list: " + ", ".join(c))
    if x["fulltext"]:
        if x.get("participants"): L.append("PARTICIPANTS TEXT: " + x["participants"])
        m = [s for s in x["cites_mates_methods"] + x["cites_mates_other"] if any(q in s for q in mates)][:7]
        if m: L.append("SENTENCES CITING LISTED PAPERS: " + " // ".join(m))
        if x["reuse_cues"]: L.append("POSSIBLE REUSE SENTENCES: " + " // ".join(x["reuse_cues"][:6]))
    else: L.append("(full text not available: judge from the above)")
    return "\n".join(L)
MAXC = 95_000
def size(h): return sum(len(sheet(p, set(h.a) | set(h.b))) for p in set(h.a) | set(h.b))
def write(P, out, maxp):
    out.mkdir(parents=True, exist_ok=True); [f.unlink() for f in list(out.glob("*.md")) + list(out.glob("*.json"))]; groups = []
    for pr, g in P.groupby("project"):
        G = nx.Graph(); G.add_edges_from(zip(g.a, g.b))
        for c in sorted(nx.connected_components(G), key=len, reverse=True):
            h = g[g.a.isin(c)].sort_values(["a", "b"])
            i = 0
            while i < len(h):  # grow a chunk until it hits the pair or character limit
                j = min(len(h), i + maxp)
                while size(h.iloc[i:j]) > MAXC and j - i > 5: j -= 3
                groups.append(h.iloc[i:j]); i = j
    batches, cur, n, c = [], [], 0, 0
    for h in groups:
        z = size(h)
        if n and (n + len(h) > maxp or c + z > MAXC): batches.append(cur); cur, n, c = [], 0, 0
        cur.append(h); n += len(h); c += z
    if cur: batches.append(cur)
    for k, b in enumerate(batches):
        L = [f"# Batch {k:02d}", ""]
        for h in b:
            ps = sorted(set(h.a) | set(h.b), key=lambda p: F[p]["year"]); L.append("=" * 20 + f" GROUP ({h.project.iloc[0]}, {len(ps)} papers, {len(h)} pairs)")
            L += [sheet(p, set(ps)) + "\n" for p in ps]; L.append("PAIRS TO JUDGE:")
            for r in h.itertuples():
                L.append(f"- {r.pair_id}: {r.a} vs {r.b} | shared authors: {r.shared or 'none'}" + (f" | COORDINATES: {coordtxt[(r.a, r.b)]}" if (r.a, r.b) in coordtxt else ""))
            L.append("")
        (out / f"batch_{k:02d}.md").write_text("\n".join(L)); (out / f"batch_{k:02d}.ids.json").write_text(json.dumps({r.pair_id: [r.a, r.b] for h in b for r in h.itertuples()}))
    return len(batches)
print(P.role.value_counts().to_dict(), len(P))
n = write(P, ROOT / "work/adjudication/primary", 62)
blind = pd.concat([P[P.role == "tier1"].sample(135, random_state=3), P[P.role != "tier1"].sample(25, random_state=3)])
m = write(blind, Path(str(ROOT / "work/second_read/batches")), 55)
print("primary batches", n, "blind pairs", len(blind), "batches", m)
