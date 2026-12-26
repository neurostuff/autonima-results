"""Load a run (decisions + rows) and one target (expert map, current map, per-study truth)."""
import pickle
import numpy as np
import auditlib as al
import fastmkda as fm


def load_run(p, r):
    f = al.COMMON / f"work/run_{p}__{r}.npz"
    d = al.BET / f"work/dec_{p}__{r}.pkl"
    if not f.exists() or not d.exists():
        return None
    gl = fm.MapLibrary.build(None, al.COMMON / f"work/gold_{p}.npz")
    return dict(p=p, r=r, dec=pickle.load(open(d, "rb")), gold=gl,
                bank=al.RowBank({"p": fm.MapLibrary.build(None, f), "g": gl}))


def load_target(run, g, c):
    dec, ix = run["dec"], run["bank"].index
    gids = [a for a, m in dec["member"].items() if g in m]
    ref = run["gold"].fit(gids).z
    P = lambda a: ix.get(f"p:{a}")
    G = lambda a: ix.get(f"g:{a}")
    now = {P(a) for a, cs in dec["note"].items() if c in cs and P(a) is not None}
    st = al.State(run["bank"], now, ref)
    inT = set(gids)
    items = {}
    for pm, s in dec["studies"].items():
        an = [a for a in s["analyses"] if P(a) is not None]
        if s["included"] and not an:
            continue                                      # nothing extracted: not an inclusion decision
        cur = {P(a) for a in an if c in dec["note"].get(a, ())}
        keep = {a for a in an if dec["match"].get(a, ("", ""))[0] in inT}
        got = {dec["match"][a][0] for a in keep}
        truth = {P(a) for a in keep} | {G(a) for a in dec["gold"].get(pm, []) if a in inT and a not in got and G(a) is not None}
        if not s["in_gold"] and s["listed"]:
            truth = set(cur)                              # expert-included paper whose coordinates the benchmark lacks: unresolvable
        # truth of each parsed analysis, for the analysis-level audit
        items[pm] = dict(cur=cur, truth=truth, an=[P(a) for a in an], an_id=an, an_truth=[a in keep for a in an],
                         an_cur=[c in dec["note"].get(a, ()) for a in an],
                         seen=s["in_gold"] or s["pool"], window=s["in_gold"] or s["in_window"], unres=(not s["in_gold"] and s["listed"]))
    return dict(p=run["p"], r=run["r"], g=g, c=c, ref=ref, state=st, items=items, n_gold=len(gids))
