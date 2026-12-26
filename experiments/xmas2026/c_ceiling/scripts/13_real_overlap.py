"""How many papers do independent expert teams actually share? Published meta-analyses of the same question, read from
the 'included studies' tables of open-access articles (work/reviews, fetched with scripts/13a_fetch_reviews.py) and from neurometabench.

A study = first-author surname + year (+ letter). Every parsed study keeps its exact cell text (tables/review_study_lists.csv).
Shares are also computed inside the publication years both reviews cover, since a later review can add newer papers."""
import re, itertools, unicodedata
import numpy as np, pandas as pd
from lxml import etree
import core as c
import json, time, urllib.parse, urllib.request

W = c.BET / "work/reviews"
SRC = {"gray matter in alcohol use disorder": [("Klaming 2019", "PMC6302237", "tbl1"), ("Li 2021", "PMC8111920", "Tab1"), ("Spindler 2021", "PMC7933165", "Tab1"), ("Stevens 2022", "PMC9616258", "tbl1"), ("Hill-Bowen 2022 (benchmark)", ("vbm_of_substance_use", "alcohol"), None)],
       "reappraisal, down-regulation": [("Messina 2015", "PMC4499672", "T1"), ("Lee 2018", "PMC6136767", "pone.0203753.t001"), ("Monachesi 2023", "PMC10403290", "T1:Reap vs. no-regulation"), ("Morawetz 2022 (benchmark)", ("emotion_regulation_2022", "decrease"), None)],
       "n-back / working memory": [("Lee 2018", "PMC6136767", "pone.0203753.t002"), ("Emch 2019 (verbal)", "PMC6581736", "T1")],
       "gray matter in PTSD": [("Klaming 2019", "PMC6302237", "tbl2"), ("Pankey 2022 (benchmark)", ("vbm_of_ptsd", "nonptsdgtptsd_merged"), None)]}


def norm(s): return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())


def cite(txt, refs):
    """'Jang et al. (2007)', 'Barch, 2007', 'Asensio et al. 66' -> (surname, year)"""
    m = re.match(r"\s*(?:\(?\d+\)?\s+)?([^\W\d_][^\d(,]*?)(?:\s+et\s+al\.?|\s+and\s|\s*&|,|\s*\(|\s+(?=(?:19|20)\d{2}))", txt + " (")
    if not m: return None
    s = m.group(1).strip(); s = norm(s) if s.lower().startswith(("van", "de", "von")) else norm(re.split(r"\s", s)[0])
    y = re.search(r"((?:19|20)\d{2})", txt)
    return (s, int(y.group(1))) if y and s else ((s, None) if s else None)


def first_authors(pmids):
    f = c.BET / "work/esummary_first_authors.json"; d = json.loads(f.read_text()) if f.exists() else {}
    todo = [x for x in pmids if x not in d and x.isdigit()]
    if todo:
        time.sleep(3)
        r = urllib.request.Request("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", data=urllib.parse.urlencode(dict(db="pubmed", retmode="json", id=",".join(todo))).encode(), headers={"User-Agent": "python-urllib"})
        r = json.loads(urllib.request.urlopen(r, timeout=60).read())["result"]; time.sleep(1.2)
        for u in r["uids"]: d[u] = [r[u]["sortfirstauthor"], int(r[u]["pubdate"][:4])]
        f.write_text(json.dumps(d))
    return d


def from_table(pmc, tid):
    tid, _, only = tid.partition(":")
    t = etree.parse(str(W / f"{pmc}.xml"), etree.XMLParser(recover=True, resolve_entities=False, no_network=True))
    refy = {}
    for r in t.iter("ref"):
        y, n = r.find(".//year"), r.find(".//surname")
        if y is not None and n is not None: refy[r.get("id")] = (norm("".join(n.itertext())), int(re.search(r"\d{4}", "".join(y.itertext())).group()))
    out = {}
    for w in t.iter("table-wrap"):
        if w.get("id") != tid: continue
        for tr in w.findall(".//tr"):
            if only and only not in " ".join(" ".join(tr.itertext()).split()): continue
            for cell in list(tr)[:2]:
                txt = " ".join(" ".join(cell.itertext()).split())
                x = [refy[r] for q in cell.iter("xref") for r in (q.get("rid") or "").split() if r in refy]
                rid = " ".join(q.get("rid") or "" for q in cell.iter("xref") if (q.get("rid") or "").split()[:1] and q.get("rid").split()[0] in refy)
                k = cite(txt, refy)
                if k and x and k[1] is None: k = x[0]
                if k and (k[1] or 'et al' in txt): out.setdefault((k[0], k[1] or 0, rid or norm(re.sub(r'\W', '', txt)) + ''.join(re.findall(r'(?:19|20)\d{2}([a-c])', txt))), txt[:80]); break
    return out


def from_gold(p, t):
    E = list(c.expert_papers(p, t)); fa = first_authors(E); nm = c.gold(p)[3]; out = {}
    for x in E:
        if x in fa: out[(norm(" ".join(fa[x][0].split()[:-1])), fa[x][1], x)] = f"PMID {x}"
        else:
            m = re.search(r"([A-Za-z-]+)\W+((?:19|20)\d{2})", nm.get(x, x)); out[(norm(m.group(1)), int(m.group(2)), x)] = nm.get(x, x)
    return out


def match(A, B):
    """greedy one-to-one: same surname (or one is a prefix of the other, >= 5 letters), year within 1"""
    used, k = set(), 0; pairs = []
    for tol in (0, 1):
        for a in A:
            if any(a == x for x, _ in pairs): continue
            for b in B:
                if b in used: continue
                if (abs(a[1] - b[1]) <= tol or (tol and not (a[1] and b[1]))) and (a[0] == b[0] or (min(len(a[0]), len(b[0])) >= 5 and (a[0].startswith(b[0]) or b[0].startswith(a[0])))):
                    used.add(b); pairs.append((a, b)); break
    return pairs


rows, lists = [], []
for q, revs in SRC.items():
    L = {n: (from_gold(*s) if isinstance(s, tuple) else from_table(s, tid)) for n, s, tid in revs}
    for n, s, tid in revs:
        lists += [dict(question=q, review=n, source=s if isinstance(s, str) else "neurometabench", table=tid, surname=k[0], year=k[1], cell=v) for k, v in L[n].items()]
        print(q, "|", n, len(L[n]), [x[:2] for x in sorted(L[n])][:4])
    for a, b in itertools.combinations(L, 2):
        A, B = L[a], L[b]; k = len(match(A, B))
        lo, hi = max(min(x[1] for x in A if x[1]), min(x[1] for x in B if x[1])), min(max(x[1] for x in A), max(x[1] for x in B))
        Aw, Bw = {x: v for x, v in A.items() if lo <= (x[1] or lo) <= hi}, {x: v for x, v in B.items() if lo <= (x[1] or lo) <= hi}; kw = len(match(Aw, Bw))
        rows.append(dict(question=q, review_a=a, review_b=b, n_a=len(A), n_b=len(B), shared=k, share_of_a=k / len(A), share_of_b=k / len(B), cosine=k / np.sqrt(len(A) * len(B)), jaccard=k / (len(A) + len(B) - k),
                         window=f"{lo}-{hi}", n_a_window=len(Aw), n_b_window=len(Bw), shared_window=kw, cosine_window=kw / np.sqrt(len(Aw) * len(Bw))))
pd.DataFrame(lists).to_csv(c.BET / "tables/review_study_lists.csv", index=False); R = pd.DataFrame(rows).round(3); R.to_csv(c.BET / "tables/real_overlap.csv", index=False)
print(R.drop(columns=["question"]).to_string()); print(R.groupby("question")[["share_of_a", "share_of_b", "cosine", "jaccard", "cosine_window"]].mean().round(2)); D = pd.read_csv(c.BET / "tables/targets.csv")
cos = lambda x: (x.shared / np.sqrt(x.n_expert * x.n_pipeline))
print("human pairs, mean cosine %.3f (range %.2f-%.2f, n %d); by question then averaged %.3f" % (R.cosine.mean(), R.cosine.min(), R.cosine.max(), len(R), R.groupby("question").cosine.mean().mean()))
print("pipeline vs experts: mean cosine %.3f, jaccard %.3f" % (cos(D).mean(), (D.shared / (D.n_expert + D.n_pipeline - D.shared)).mean()))
# what those real teams' paper lists imply for r2 with the benchmark map (theta from the benchmark's own papers), next to the pipeline
th = pd.read_csv(c.BET / "tables/ceiling.csv").set_index("target"); out = []
for t, q in (("alcohol", "gray matter in alcohol use disorder"), ("decrease", "reappraisal, down-regulation"), ("nonptsdgtptsd_merged", "gray matter in PTSD")):
    e = th.loc[t]
    for r in R[(R.question == q) & R.review_b.str.contains("benchmark")].itertuples():
        out.append(dict(target=t, second_review=r.review_a, n_expert=int(e.n_expert), n_second=r.n_a, shared=r.shared, cosine=r.cosine, expected_r2=round(c.model_r(e.theta, e.n_expert, r.n_a, r.shared) ** 2, 3), expected_r2_no_shared_noise=round(c.model_r(e.theta, e.n_expert, r.n_a, 0) ** 2, 3)))
    out.append(dict(target=t, second_review="PIPELINE (observed r2 %.3f)" % e.r2_obs, n_expert=int(e.n_expert), n_second=int(e.n_pipeline), shared=int(e.shared), cosine=round(e.shared / np.sqrt(e.n_expert * e.n_pipeline), 3), expected_r2=round(e.C, 3), expected_r2_no_shared_noise=round(e.C_k0, 3)))
O = pd.DataFrame(out); O.to_csv(c.BET / "tables/real_teams_expected_r2.csv", index=False); print(O.to_string())
