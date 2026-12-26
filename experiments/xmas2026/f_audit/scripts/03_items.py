"""Per target: one row per auditable decision with truth-free influence and features, plus the expert answer.
-> work/items_<tier>.pkl (list of targets), tables/targets_<tier>.csv"""
import pickle, sys
import numpy as np, pandas as pd
import auditlib as al
from common_load import load_run, load_target
rng = np.random.default_rng(1)


def typicality(st, rows):
    """How well a study's foci agree with the rest of the map: mean z (study removed) in its voxels, in map sd units."""
    if not rows:
        return np.nan
    own = np.zeros(st.b.nvox, np.int32)
    for k in rows:
        if k in st.rows: own[st.b.vox(k)] += 1
    v = np.unique(np.concatenate([st.b.vox(k) for k in rows]))
    z = st.zmap(); sd = z.std()
    return float((st.z[st.count[v] - own[v]].mean() - z.mean()) / sd) if sd else 0.0


def build(tier, runs):
    out, summ = [], []
    for p, r in runs.items():
        run = load_run(p, r)
        if run is None: print("missing", p, r); continue
        d = run["dec"]
        for g, c in d["pairs"]:
            t = load_target(run, g, c); st, items = t["state"], t["items"]
            if not st.rows: print("empty", p, c); continue
            allan = sorted({k for it in items.values() for k in it["an"]})
            samp = rng.choice(allan, min(60, len(allan)), replace=False)
            addmed = float(np.median([1 - st.what_if([int(k)], [])[0] for k in samp if k not in st.rows] or [0]))
            S, A = [], []
            for pm, it in items.items():
                s = d["studies"][pm]
                nc = len(it["cur"])
                if nc: infl = 1 - st.what_if([], it["cur"])[0]
                elif it["an"]: infl = float(np.mean([1 - st.what_if([k], [])[0] for k in it["an"]]))
                else: infl = addmed
                foci = [d["nfoci"][a] for a in it["an_id"]]
                fsel = sum(f for f, cu in zip(foci, it["an_cur"]) if cu)
                S.append(dict(pmid=pm, state="in" if nc else ("none_selected" if s["included"] else ("excluded" if it["an"] else "excluded_nocoord")),
                              infl=infl, foci=fsel if nc else (np.mean(foci) if foci else np.nan), conf=s["conf"], conf_ab=s["conf_ab"],
                              n_an=len(it["an"]), n_sel=nc, typ=typicality(st, it["cur"] or it["an"]), hedge=s["hedge"], n_inc=s["n_inc"], n_exc=s["n_exc"],
                              n_targets=len({x for a in it["an_id"] for x in d["note"].get(a, ())}), year=s["year"],
                              cur=it["cur"], truth=it["truth"], seen=it["seen"], window=it["window"], unres=it["unres"], in_gold=s["in_gold"]))
                if s["included"]:
                    for k, aid, tr, cu, nf in zip(it["an"], it["an_id"], it["an_truth"], it["an_cur"], foci):
                        w = st.what_if([], [k])[0] if k in st.rows else st.what_if([k], [])[0]
                        rs = d["reason"].get(aid, {}).get(c, (cu, "", 0, 0))
                        A.append(dict(aid=aid, pmid=pm, k=k, infl=1 - w, foci=nf, conf=s["conf"], sel=cu, truth=tr if not it["unres"] else cu, n_an=len(it["an"]), n_sel=nc,
                                      typ=typicality(st, [k]), hedge=len(__import__("re").findall(r"\b(however|although|unclear|ambigu\w*|borderline|may|might|appears?|likely|uncertain|but)\b", rs[1])),
                                      n_inc=rs[2], n_exc=rs[3], n_targets=len(d["note"].get(aid, ())), seen=it["seen"], window=it["window"], in_gold=s["in_gold"]))
            S, A = pd.DataFrame(S), pd.DataFrame(A)
            t.update(S=S, A=A, rows=set(st.rows), bank=None, addmed=addmed)
            row = dict(project=p, run=r, target=g, column=c, n_rows=len(st.rows), r2_before=st.r2_ref(), n_items=len(S), n_analyses=len(A))
            for sc in ("lenient", "window", "strict"):
                tr = corrected(S, sc)
                q = al.State(run["bank"], (t["rows"] - set().union(*S.cur)) | set().union(*tr), t["ref"])
                row[f"err_{sc}"] = float(np.mean([a != b for a, b in zip(tr, S.cur)])); row[f"r2_full_{sc}"] = q.r2_ref()
            q = al.State(run["bank"], (t["rows"] - set(A.k)) | set(A.k[A.truth]), t["ref"]); row["r2_full_analysis"] = q.r2_ref(); row["err_analysis"] = float((A.truth != A.sel).mean())
            summ.append(row); del t["state"], t["items"]; out.append(t)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pickle.dump(out, open(al.BET / f"work/items_{tier}.pkl", "wb")); pd.DataFrame(summ).to_csv(al.BET / f"tables/targets_{tier}.csv", index=False)


def corrected(S, scenario):
    """The rows each study would contribute after a check, under a truth scenario."""
    if scenario == "lenient": return list(S.truth)
    f = S.seen if scenario == "strict" else S.window
    return [t if ok else c for t, c, ok in zip(S.truth, S.cur, f)]


if __name__ == "__main__":
    tier = sys.argv[1]; build(tier, dict(initial=al.INITIAL, untuned=al.UNTUNED)[tier])
