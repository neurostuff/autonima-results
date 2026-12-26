"""Validate every coder file, attach locations, and write the private claim table (work/ only) plus public counts."""
import json, sys, collections
from pathlib import Path
import numpy as np, pandas as pd
import validate_claims as vc
from nimare.utils import tal2mni
from masks import points, M
D = Path(__file__).resolve().parents[1]; W = D/'work'; BL = Path(sys.argv[1]) if len(sys.argv) > 1 else None
papers = {x['pid']: x for x in json.load(open(W/'papers.json'))}; dom = pd.read_table(D/'scripts'/'concepts.tsv').set_index('concept').domain; fam = pd.read_table(D/'scripts'/'regions.tsv').set_index('region').family
def load(batch, out):
    e, n = vc.check(batch, out); print(Path(out).name, 'claims', n, 'problems', len(e)); [print('   ', x) for x in e[:8]]
    return json.loads(Path(out).read_text()), len(e)
def rows(J, coder):
    r = []
    for x in J:
        for i, c in enumerate(x.get('claims', []) if x['eligible'] else [], 1):
            r.append(dict(coder=coder, pid=x['pid'], era=papers[x['pid']]['era'], k=i, **{f: c.get(f) for f in ('para','quote','region_text','region_id','hemi','peak_ids','process_text','concepts','direction','strength','cited','decoder')}, designed=x.get('designed_concepts', [])))
    return r
P, Pm, S, bad = [], [], [], 0
for b in range(1, 7):
    J, e = load(W/f'primary_kit/batches/primary_{b}.txt', W/f'primary_kit/out/primary_{b}.json'); bad += e; Pm += J; P += rows(J, f'p{b}')
Sm = []
if BL:
    for b in (1, 2): J, e = load(BL/f'batches/second_{b}.txt', BL/f'out/second_{b}.json'); bad += e; Sm += J; S += rows(J, f's{b}')
def loc(df):
    pk, d, raw = [], [], []
    for r in df.itertuples():
        a = papers[r.pid]; K = {p['id']: p['xyz'] for p in a['peaks']}; xyz = np.array([K[k] for k in r.peak_ids], float).reshape(-1, 3)
        if len(xyz) and a['space'] == 'TAL': xyz = tal2mni(xyz) if len(xyz) != 3 else np.vstack([tal2mni(xyz[[0, 0]])[:1], tal2mni(xyz[[1, 1]])[:1], tal2mni(xyz[[2, 2]])[:1]])
        m = points(r.region_id, 'U'); raw.append(xyz.round(1).tolist())
        if len(xyz) and m is not None: xyz = xyz[[np.sqrt(((m-q)**2).sum(1)).min() <= 15 for q in xyz]]     # plausibility rule, see PREDICTION.md deviations
        pk.append(xyz.round(1).tolist())
        d.append(float(np.median([np.sqrt(((m-q)**2).sum(1)).min() for q in xyz])) if len(xyz) and m is not None else np.nan)
    df['peaks_mni'] = pk; df['peaks_raw'] = raw; df['peak_to_mask_mm'] = d; df['family'] = df.region_id.map(fam); df['concept'] = [c[0] if c else None for c in df.concepts]; df['domain'] = df.concept.map(dom)
    return df
P = loc(pd.DataFrame(P)); P['cid'] = [f'C{i:04d}' for i in range(1, len(P)+1)]
json.dump(P.to_dict('records'), open(W/'claims_primary.json', 'w'), indent=1)
if S: S = loc(pd.DataFrame(S)); json.dump(S.to_dict('records'), open(W/'claims_second.json', 'w'), indent=1); json.dump(Sm, open(W/'second_meta.json', 'w'))
json.dump(Pm, open(W/'primary_meta.json', 'w'))
el = pd.DataFrame([dict(pid=x['pid'], era=papers[x['pid']]['era'], eligible=x['eligible'], n=len(x['claims']) if x['eligible'] else 0) for x in Pm])
mapped = P.concept.notna(); hasloc = P.peaks_mni.map(len).gt(0) | P.region_id.isin(M)
out = dict(validator_problems=bad, papers=len(el), eligible=int(el.eligible.sum()), eligible_by_era=el[el.eligible].era.value_counts().sort_index().to_dict(), papers_with_claim=int((el.n > 0).sum()),
  claims=len(P), claims_by_era=P.era.value_counts().sort_index().to_dict(), median_claims_per_eligible=float(el[el.eligible].n.median()), mappable=float(mapped.mean()), located_by_own_peak=float(P.peaks_mni.map(len).gt(0).mean()),
  located_any=float(hasloc.mean()), scorable=int((mapped & hasloc).sum()), strength=P.strength.value_counts(normalize=True).round(3).to_dict(), cited=float(P.cited.mean()), decoder=float(P.decoder.mean()), decoder_n=int(P.decoder.sum()), direction=P.direction.value_counts(normalize=True).round(3).to_dict(),
  matched_peaks=int(P.peaks_raw.map(len).sum()), matched_peaks_dropped_gt15mm=int(P.peaks_raw.map(len).sum()-P.peaks_mni.map(len).sum()), claims_that_fell_back_to_mask=int(((P.peaks_raw.map(len) > 0) & (P.peaks_mni.map(len) == 0)).sum()))
print(json.dumps(out, indent=1)); json.dump(out, open(D/'tables'/'claim_counts.json', 'w'), indent=1)
