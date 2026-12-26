#!/usr/bin/env python3
"""Which studies is one meta-analytic map leaning on? A ranked list for a person to look at, with a reason per study.

    python audit_queue.py studyset.json annotation.json COLUMN [--confidence fulltext_screening_results.json]
                          [--rank foci|influence] [--top 20] [--checked PMID,PMID] [--json queue.json]
                          [--wrong-in E/N --wrong-out E/N]

Needs numpy, scipy, nibabel. A brain mask and the cortical atlas are taken from NiMARE's resources if it is
installed; otherwise give --mask (and, optionally, --atlas: HarvardOxford-cort-maxprob-thr25-2mm.nii.gz).

It refits the map (MKDA, 10 mm, approximate null, FDR 0.05: the lab's settings) with each study's decision
reversed: a study in the map is taken out; a study with analyses on file but none selected is put in (the average
over its analyses). Refits are exact and take milliseconds, because MKDA is a count.
  --rank foci       most foci first. The default: it needs no refit, and over all maps no cleverer ranking was
                    reliably better (in maps of 40 studies or fewer, influence x a fitted P(error) was).
  --rank influence  largest change in the map first.

READ THIS BEFORE USING IT AS AN AUDIT. On the lab's benchmark, correcting 20 decisions from either list moved the
map towards the experts' own list of papers, but did NOT make it agree better with expert papers held out of the
comparison (../README.md). So it shows what the map depends on; it is not evidence that 20 checks make a map better.

--wrong-in / --wrong-out: check a RANDOM 10 of the studies in the map and 10 of the others (the script names them),
then give how many were wrong, e.g. --wrong-in 1/10 --wrong-out 0/10, to get a bound on how far the map could move.
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.stats import beta, norm

Z = 1.96
HO = ("Frontal pole|Insula|Superior frontal gyrus|Middle frontal gyrus|Inferior frontal gyrus (triangularis)|Inferior frontal gyrus (opercularis)|"
      "Precentral gyrus|Temporal pole|Superior temporal gyrus (ant)|Superior temporal gyrus (post)|Middle temporal gyrus (ant)|Middle temporal gyrus (post)|"
      "Middle temporal gyrus (temporo-occipital)|Inferior temporal gyrus (ant)|Inferior temporal gyrus (post)|Inferior temporal gyrus (temporo-occipital)|"
      "Postcentral gyrus|Superior parietal lobule|Supramarginal gyrus (ant)|Supramarginal gyrus (post)|Angular gyrus|Lateral occipital cortex (sup)|"
      "Lateral occipital cortex (inf)|Intracalcarine cortex|Frontal medial cortex|Supplementary motor area|Subcallosal cortex|Paracingulate gyrus|"
      "Anterior cingulate|Posterior cingulate|Precuneus|Cuneus|Orbitofrontal cortex|Parahippocampal gyrus (ant)|Parahippocampal gyrus (post)|Lingual gyrus|"
      "Temporal fusiform (ant)|Temporal fusiform (post)|Temporo-occipital fusiform|Occipital fusiform|Frontal operculum|Central operculum|Parietal operculum|"
      "Planum polare|Heschl's gyrus|Planum temporale|Supracalcarine cortex|Occipital pole").split("|")
MNI2TAL = np.array([[.9357, .0029, -.0072, -1.0423], [-.0065, .9396, -.0726, -1.3940], [.0103, .0752, .8967, 3.6475], [0, 0, 0, 1]])


def die(msg):
    sys.exit(f"audit_queue: {msg}")


def resource(name):
    try:
        import importlib.util
        p = Path(importlib.util.find_spec("nimare").origin).parent / "resources" / name
        return p if p.exists() else None
    except (ImportError, AttributeError):
        return None


class Brain:
    def __init__(self, mask, atlas):
        img = nib.load(mask); self.aff = img.affine; self.mask = np.asarray(img.dataobj) > 0; self.shape = self.mask.shape
        self.pos = np.full(self.shape, -1); self.pos[self.mask] = np.arange(self.mask.sum()); self.n = int(self.mask.sum())
        v = np.abs(np.diag(self.aff)[:3]); g = np.stack(np.meshgrid(*[np.arange(-int(10 // s) - 1, int(10 // s) + 2) for s in v], indexing="ij"), -1).reshape(-1, 3)
        self.ball = g[np.sqrt(((g * v) ** 2).sum(1)) <= 10]
        self.atlas = np.asarray(nib.load(atlas).dataobj).astype(int) if atlas else None
        if self.atlas is not None and self.atlas.shape != self.shape: self.atlas = None

    def row(self, points):
        """Voxels within 10 mm of any focus (NiMARE's MKDA kernel; missing space is read as MNI, as in autonima)."""
        xyz = []
        for p in points:
            c = np.array(p["coordinates"], float)
            if c.shape != (3,) or not np.isfinite(c).all(): continue
            if str(p.get("space") or "").upper().startswith("TAL"): c = (np.linalg.inv(MNI2TAL) @ np.r_[c, 1])[:3]
            xyz.append(c)
        if not xyz: return np.zeros(0, int), 0
        ijk = nib.affines.apply_affine(np.linalg.inv(self.aff), np.array(xyz)).astype(int)
        v = (ijk[:, None] + self.ball[None]).reshape(-1, 3); v = v[((v >= 0) & (v < self.shape)).all(1)]
        k = np.unique(self.pos[tuple(v.T)]); return k[k >= 0], len(xyz)

    def name(self, vox):
        """Region and side at the strongest voxel of a cluster."""
        i = np.argwhere(self.mask)[vox]; x, y, z = nib.affines.apply_affine(self.aff, i).round().astype(int)
        lab = int(self.atlas[tuple(i)]) if self.atlas is not None else 0
        side = "midline " if abs(x) < 6 else "left " if x < 0 else "right "
        return f"{side}{HO[lab - 1].lower() if 0 < lab <= len(HO) else 'subcortical/other'} ({x}, {y}, {z})"


def null(p):
    P = [np.array([1 - q, q]) for q in p]
    while len(P) > 1: P = [np.convolve(P[i], P[i + 1]) if i + 1 < len(P) else P[i] for i in range(0, len(P), 2)]
    return np.clip(np.cumsum(P[0][::-1])[::-1], np.finfo(float).tiny, 1)      # P(count >= c)


def bh_sig(p):
    o = np.sort(p); ok = np.flatnonzero(o * len(p) / np.arange(1, len(p) + 1) <= 2 * norm.sf(Z)); return p <= o[ok[-1]] if len(ok) else np.zeros(len(p), bool)


class Map:
    def __init__(self, count, props):
        self.count, self.props = count, list(props); self.p = null(self.props)[count] if self.props else np.ones(len(count)); self.z = np.clip(norm.isf(self.p), 0, None)

    def changed(self, add, drop, rows, props):
        c = self.count.copy(); pr = list(self.props)
        for a in drop: c[rows[a]] -= 1; pr.remove(props[a])
        for a in add: c[rows[a]] += 1; pr.append(props[a])
        return Map(c, pr)


def r2(a, b):
    return float(np.corrcoef(a, b)[0, 1] ** 2) if a.std() > 0 and b.std() > 0 else 0.0


def clusters(brain, m, minvox=20):
    vol = np.zeros(brain.shape, bool); vol[brain.mask] = bh_sig(m.p); lab, n = ndimage.label(vol); lab = lab[brain.mask]; size = np.bincount(lab, minlength=n + 1); out = []
    for i in np.flatnonzero(size >= minvox):
        if i: v = np.flatnonzero(lab == i); out.append((v, v[np.argmax(m.z[v])]))
    return sorted(out, key=lambda c: -len(c[0]))


def reason(brain, base, base_cl, new, verb):
    """What a reader would see change."""
    sig = bh_sig(new.p); lost = [c for c in base_cl if not sig[c[0]].any()]; half = [c for c in base_cl if 0 < sig[c[0]].mean() < .5]
    new_cl = [c for c in clusters(brain, new) if not bh_sig(base.p)[c[0]].any()]; say = []
    if lost: say.append(f"the {brain.name(lost[0][1])} cluster disappears" + (f" (and {len(lost) - 1} smaller)" if len(lost) > 1 else ""))
    if half: say.append(f"the {brain.name(half[0][1])} cluster loses over half its volume")
    if new_cl: say.append(f"a {brain.name(new_cl[0][1])} cluster appears")
    if say: return f"{verb}, " + "; ".join(say)
    d = np.abs(new.z - base.z); return f"{verb}, no cluster comes or goes; the biggest shift is in the {brain.name(int(np.argmax(d)))}"


def fraction(t):
    try:
        e, n = (int(x) for x in t.split("/")); assert 0 <= e <= n and n > 0; return e, n
    except (ValueError, AssertionError):
        raise argparse.ArgumentTypeError("give wrong/checked, e.g. 1/10")


def upper(e, n):
    """One-sided 95% upper bound on a rate (Clopper-Pearson)."""
    return 1.0 if e >= n else float(beta.ppf(.95, e + 1, n - e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("studyset"); ap.add_argument("annotation"); ap.add_argument("column"); ap.add_argument("--confidence", help="full-text decisions (fulltext_screening_results.json, or a list of {study_id, decision, confidence})"); ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--checked", default="", help="study ids already checked (comma-separated)"); ap.add_argument("--rank", choices=("foci", "influence"), default="foci"); ap.add_argument("--wrong-in", type=fraction); ap.add_argument("--wrong-out", type=fraction); ap.add_argument("--draws", type=int, default=100); ap.add_argument("--mask"); ap.add_argument("--atlas"); ap.add_argument("--json"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    mask = a.mask or resource("templates/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz") or die("no brain mask: give --mask"); brain = Brain(mask, a.atlas or resource("atlases/HarvardOxford-cort-maxprob-thr25-2mm.nii.gz"))
    ss = json.loads(Path(a.studyset).read_text()); an = json.loads(Path(a.annotation).read_text()); an = an[0] if isinstance(an, list) else an
    note = {n["analysis"]: n["note"] for n in an["notes"]}
    if not any(a.column in v for v in note.values()): die(f"no column {a.column!r}; the annotation has {sorted({k for v in note.values() for k in v})}")
    dec = {}
    if a.confidence:
        d = json.loads(Path(a.confidence).read_text()); dec = {str(x["study_id"]): x for x in (d["screening_results"] if isinstance(d, dict) else d)}
    rows, props, study = {}, {}, {}
    for s in ss["studies"]:
        sid = str(s.get("pmid") or s["id"]); an_ = []
        for x in s["analyses"]:
            if x["id"] not in note or x["id"] in rows: continue
            r, nf = brain.row(x.get("points") or [])
            if not nf: continue
            rows[x["id"]], props[x["id"]] = r, len(r) / brain.n; an_.append((x["id"], nf, note[x["id"]].get(a.column) is True, x.get("name") or ""))
        if an_: study.setdefault(sid, dict(name=s.get("name") or "", an=[]))["an"] += an_
    on = [x[0] for s in study.values() for x in s["an"] if x[2]]
    if not on: die(f"nothing is selected for {a.column!r}")
    count = np.zeros(brain.n, int)
    for k in on: count[rows[k]] += 1
    base = Map(count, [props[k] for k in on]); cl = clusters(brain, base); done = {x.strip() for x in a.checked.split(",") if x.strip()}; items = []; skipped = 0
    for sid, s in study.items():
        if dec and not str(dec.get(sid, {}).get("decision", "")).startswith(("include", "exclude")) and not any(x[2] for x in s["an"]): skipped += 1; continue
        sel = [x[0] for x in s["an"] if x[2]]; un = [x[0] for x in s["an"] if not x[2]]
        excl = str(dec.get(sid, {}).get("decision", "")).startswith("exclude"); state = "in" if sel else "excluded" if excl else "none_selected"
        if sel: ch = 1 - r2(base.z, base.changed([], sel, rows, props).z)
        else: ch = float(np.mean([1 - r2(base.z, base.changed([k], [], rows, props).z) for k in un[:12]]))
        items.append(dict(study=sid, title=s["name"], state=state, analyses_in_map=len(sel), analyses_on_file=len(s["an"]), foci_in_map=sum(x[1] for x in s["an"] if x[2]), foci=sum(x[1] for x in s["an"] if x[2]) if sel else float(np.mean([x[1] for x in s["an"]])), map_change=ch,
                          confidence=dec.get(sid, {}).get("confidence"), sel=sel, un=un))
    items.sort(key=lambda x: -x["map_change" if a.rank == "influence" else "foci"]); todo = [x for x in items if x["study"] not in done]; top = todo[:a.top]
    print(f"{a.column}: {len(on)} analyses from {sum(x['state'] == 'in' for x in items)} studies in the map, {len(cl)} clusters; {len(items)} studies with coordinates, {len(done & set(study))} already checked" + (f"; {skipped} with coordinates but no full-text decision left out" if skipped else "") + "\n")
    for i, x in enumerate(top, 1):
        if x["state"] == "in": x["reason"] = reason(brain, base, cl, base.changed([], x["sel"], rows, props), "without this study")
        else:
            k = max(x["un"][:12], key=lambda k: 1 - r2(base.z, base.changed([k], [], rows, props).z)); x["reason"] = reason(brain, base, cl, base.changed([k], [], rows, props), "with one of its analyses added")
        kind = {"in": f"in the map with {x['analyses_in_map']} of {x['analyses_on_file']} analyses, {x['foci_in_map']} foci", "none_selected": f"omitted? included, but none of its {x['analyses_on_file']} analyses selected", "excluded": f"omitted? excluded at full text, {x['analyses_on_file']} analyses on file"}[x["state"]]
        print(f"{i:3d}. {x['study']}  {x['title'][:90]}\n     {kind}{'' if x['confidence'] is None else '; stated confidence ' + str(x['confidence'])}\n     {x['reason']} (map r2 with itself {1 - x['map_change']:.3f})")
    rng = np.random.default_rng(a.seed); I = [x for x in todo if x["sel"]]; O = [x for x in todo if not x["sel"]]
    if not (a.wrong_in and a.wrong_out):
        pick = lambda L: ", ".join(L[i]["study"] for i in sorted(rng.permutation(len(L))[:10]))
        print(f"\nHow far could the map still move? The list above cannot say, because it is not a random sample. Check these at random:\n  in the map:     {pick(I)}\n  not in the map: {pick(O)}\n  then rerun with --checked, --wrong-in WRONG/CHECKED and --wrong-out WRONG/CHECKED.")
    else:
        ui, uo = upper(*a.wrong_in), upper(*a.wrong_out); v = []
        for _ in range(a.draws):
            drop = [k for x in I if rng.random() < ui for k in x["sel"]]; add = [x["un"][rng.integers(len(x["un"]))] for x in O if rng.random() < uo]
            v.append(r2(base.z, base.changed(add, drop, rows, props).z) if len(drop) < len(on) else 0.0)
        print(f"\nWrong in your random checks: {a.wrong_in[0]} of {a.wrong_in[1]} in the map, {a.wrong_out[0]} of {a.wrong_out[1]} outside it. Taking the worst rates consistent with that ({ui:.0%} and {uo:.0%}),\n"
              f"correcting all {len(todo)} unchecked decisions would leave the map's r2 with itself above {np.percentile(v, 5):.2f}.\n"
              "  In benchmark tests a bound made this way held in 95% of audits, but only 74% to 90% when the review was as error-prone as an untuned first run.\n"
              "  It says how far the map would MOVE, not that it would improve, and nothing about papers with no coordinates on file.")
    if a.json: Path(a.json).write_text(json.dumps([{k: v for k, v in x.items() if k not in ("sel", "un")} for x in items], indent=1))


if __name__ == "__main__":
    main()
