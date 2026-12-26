#!/usr/bin/env python3
"""Reverse-inference linter.
  lint.py prepare --text discussion.txt [--coords peaks.csv] [--title T] [--abstract A.txt] --out reading.txt
  (an LLM reads reading.txt with SKILL.md and writes claims.json)
  lint.py score --reading reading.txt --claims claims.json [--space MNI|TAL] [--pmid ID] [--json out.json] [--out report.md]
peaks.csv: columns label,x,y,z and optionally context. Coordinates written in the text as (x, y, z) are picked up too.
--pmid removes the paper itself from the reference corpus when it is one of Neurosynth's 14,371 studies."""
import argparse, csv, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def prepare(a):
    from jats import XYZ, XYZ2, PAREN, fnum, ok, MINUS
    paras = [re.sub(r'\s+', ' ', p).strip() for p in re.split(r'\n\s*\n', Path(a.text).read_text().translate(MINUS)) if p.strip()]
    pk = []
    if a.coords:
        for r in csv.DictReader(open(a.coords)):
            r = {k.lower().strip(): v for k, v in r.items() if k}; pk.append((r.get('context', '') or 'table', r.get('label', ''), [float(r[c]) for c in 'xyz']))
    for i, p in enumerate(paras, 1):
        for rx in (XYZ, XYZ2, PAREN):
            for m in rx.finditer(p):
                v = [fnum(g) for g in m.groups()]
                if ok(*v) and any(abs(q) >= 10 for q in v) and all(v != q[2] for q in pk): pk.append((f'text D{i}', p[max(0, m.start()-90):m.start()].strip(), v))
    o = ['=== PAPER DOC ===', 'TITLE: '+(a.title or ''), 'ABSTRACT: '+(re.sub(r'\s+', ' ', Path(a.abstract).read_text()) if a.abstract else ''), '', 'PEAKS (id | context | row label | x y z)']
    o += [f"K{k} | {c} | {l} | {' '.join(f'{q:g}' for q in v)}" for k, (c, l, v) in enumerate(pk, 1)] + ['', 'DISCUSSION'] + [f'[D{i}] {p}' for i, p in enumerate(paras, 1)]
    Path(a.out).write_text('\n'.join(o)+'\n'); print(f'{len(paras)} paragraphs, {len(pk)} peaks -> {a.out}')
NAMES = dict(fear_threat='fear or threat', anger_aggression='anger or aggression', punishment_loss='punishment or loss', risk_uncertainty='risk or uncertainty', sadness_mood='sadness or mood', taste_food='taste or food',
  association_binding='associative binding', effort_difficulty='mental effort or difficulty', appraisal_evaluation='appraisal or evaluation', pitch_music='pitch or music', skill_expertise='skill or expertise', self_referential='self-referential processing',
  goal_directed='goal-directed behaviour', internal_thought='internally directed thought', visual_word_form='visual word processing', rule_use='rule use', tool_use='tool use', context='contextual processing', action='action representation', color='colour', valuation='subjective value')
def name(c): return NAMES.get(c, c.replace('_', ' '))
def listing(xs): xs = [name(x['concept'])+f" ({x['bf']:.1f})" for x in xs]; return xs[0] if len(xs) == 1 else ', '.join(xs[:-1])+' and '+xs[-1]
def rewrite(c, r):
    P = c['process_text']; g = name(r['concept']); act = {'increase': 'activity', 'decrease': 'reduced activity', 'absent': 'no reliable activity'}[r['finding']]; reg = c['region_text']; riv = r['stronger'][:3]
    if r['verdict'] == 'NOT TESTABLE': return f"We found no reliable activity in {reg}. That says little about {P}: most studies of {g} ({1-r['p_given_term']:.0%}) also report no peak at this location."
    lead = f"We observed {act} in {reg}"; alt = f" Processes that score at least as high here: {listing(riv)}." if riv else ''
    if r['verdict'] == 'SUPPORTED': return f"{lead}, which is consistent with {'less ' if r['finding'] == 'decrease' else ''}involvement of {g} ({P}). Studies of {g} report a peak here {r['bf']:.1f} times as often as other studies. Location alone does not establish it: a study picked at random has a {r['prevalence']:.1%} chance of concerning {g}, and a peak here raises that to {r['post_base']:.1%}.{alt}"
    if r['verdict'] in ('NOT SPECIFIC', 'WEAK'): return f"{lead}. {P[0].upper()+P[1:]} is one possible reading (Bayes factor {r['bf']:.1f} for {g}), but the location does not single it out.{alt}"
    return f"{lead}. The published coordinate record does not link this location to {g} more than to other topics (Bayes factor {r['bf']:.1f}, 95% interval {r['lo']:.1f} to {r['hi']:.1f}), so we do not infer {P} from it.{alt}"
def score(a):
    import validate_claims as vc
    J = json.loads(Path(a.claims).read_text()); J = J if isinstance(J, list) else [J]
    errs, n = vc.check(a.reading, a.claims)
    if errs: print('CLAIMS FILE HAS PROBLEMS (fix before trusting the report):\n  '+'\n  '.join(errs))
    if errs and not a.force: sys.exit(1)
    from engine import Corpus; from masks import points; from nimare.utils import tal2mni
    C = Corpus(); keep = np.ones(C.n, bool); own = C.idx.get(str(a.pmid)) if a.pmid else None
    if own is not None: keep[own] = False
    pm = '' if not a.pmid else f'PubMed id {a.pmid} is in the reference corpus and was removed.' if own is not None else f'PubMed id {a.pmid} is not in the reference corpus, so nothing had to be removed.'
    if pm: print(pm)
    K = {}
    for blk in re.split(r'(?m)^=== PAPER ', Path(a.reading).read_text())[1:]:
        pid = blk.split(' ===', 1)[0]; K[pid] = {m.group(1): [float(v) for v in m.group(2).split()] for m in re.finditer(r'(?m)^(K\d+) \|.*\| (-?[\d.]+ -?[\d.]+ -?[\d.]+)$', blk)}
    res = []
    for x in J:
        for c in x.get('claims', []):
            r = dict(pid=x['pid'], quote=c['quote'], region=c['region_text'], hemi=c['hemi'], process_text=c['process_text'], strength=c['strength'], cited=c['cited'], decoder=c['decoder'], finding=c.get('finding') or ('decrease' if c['direction'] == 'less' else 'increase'))
            xyz = [K[x['pid']][k] for k in c['peak_ids'] if k in K[x['pid']]]
            if xyz:
                p = np.array(xyz); p = tal2mni(np.vstack([p, p, p, p]))[:len(p)] if a.space == 'TAL' else p; r['location'] = 'own peak(s) '+'; '.join('('+', '.join(f'{q:g}' for q in v)+')' for v in p.round())
            else: p = points(c['region_id'], c['hemi']); r['location'] = f"atlas mask for {c['region_id']} (hemisphere {c['hemi']}), because no own peak was matched; less precise than a peak" if p is not None else None
            if p is None or not c['concepts']: r['verdict'] = 'UNSCORABLE'; r['why'] = 'region has no peak or mask' if p is None else 'process is not in the 113-concept vocabulary'; res.append(r); continue
            v = C.act(p); b, p0, nT = C.bf(v, keep); se = C.bf_se(v, keep); vd = C.tool_verdict(b, se); i = C.ci[c['concepts'][0]]; pr = C.T[keep].mean(0)
            post = b*pr/(b*pr+1-pr); order = np.argsort(-b); lo = b*np.exp(-1.96*se)
            r.update(concept=C.con[i], process=name(C.con[i]), bf=float(b[i]), lo=float(lo[i]), hi=float(b[i]*np.exp(1.96*se[i])), post50=float(b[i]/(1+b[i])), post_base=float(post[i]), prevalence=float(pr[i]), rank=int((b > b[i]).sum()+1), n_concepts=len(b), base_rate=float(p0), n_studies=int(nT[i]), verdict='NOT TESTABLE' if r['finding'] == 'absent' else str(vd[i]), p_given_term=float(v[keep][C.T[keep, i]].mean()),
                     stronger=[dict(concept=C.con[j], bf=float(b[j]), other_domain=C.dom[C.con[j]] != C.dom[C.con[i]]) for j in order if j != i and b[j] >= b[i] and lo[j] > 1], also=[dict(concept=k, bf=float(b[C.ci[k]])) for k in c['concepts'][1:]]); r['rewording'] = rewrite(c, r); res.append(r)
    o = ['# Reverse-inference lint report', '', f'{len(res)} claims. Reference: Neurosynth v7, {int(keep.sum()):,} studies, 8 mm. '+(pm+' ' if pm else '')+'\n\nVerdicts. SUPPORTED: Bayes factor of at least 2 with its 95% lower bound above 1, in the top 10% of 113 processes here, and no process from another domain scores as high. NOT SPECIFIC: elevated, but a process from another domain scores as high or higher. WEAK: elevated, but below those bars. NOT SUPPORTED: lower bound at or below 1. NOT TESTABLE: the claim rests on absent activity. For scale, 28 textbook pairs average a Bayes factor of 2.7, and only 43% of them reach 3, the stricter bar also used in the audit. With only a single peak to go on, 14% of textbook locations are wrongly called NOT SUPPORTED. Lack of support in this record is not refutation: abstract terms are noisy tags, and rare or new constructs are poorly covered.', '']
    for i, r in enumerate(sorted(res, key=lambda r: ['NOT SUPPORTED','NOT TESTABLE','NOT SPECIFIC','WEAK','SUPPORTED','UNSCORABLE'].index(r['verdict'])), 1):
        o += [f"## {i}. {r['verdict']}: {r['region']} -> {r['process_text']}", '', f"> {r['quote']}", '']
        if r['verdict'] == 'UNSCORABLE': o += [f"Not scored: {r['why']}.", '']; continue
        o += [f"- Location: {r['location']}; active in {r['base_rate']:.1%} of all studies", f"- Process scored as {name(r['concept'])} ({r['n_studies']} studies)" + (f"; the second choice, {listing(r['also'])}, is shown for comparison and not used in the verdict" if r['also'] else ''), f"- Finding interpreted: {r['finding']}", f"- Bayes factor {r['bf']:.2f} (95% interval {r['lo']:.2f} to {r['hi']:.2f}); rank {r['rank']} of {r['n_concepts']} processes at this location",
              f"- Posterior: {r['post50']:.0%} from a 50% prior; {r['post_base']:.0%} from the {r['prevalence']:.1%} base rate", f"- Processes scoring at least as high here: {listing(r['stronger'][:12]) + (f', and {len(r["stronger"])-12} more' if len(r['stronger']) > 12 else '') if r['stronger'] else 'none'}",
              f"- As written: {r['strength']}{', with a citation' if r['cited'] else ', no citation'}{', with decoder or base-rate evidence' if r['decoder'] else ''}", f"- Suggested wording: \"{r['rewording']}\"", '']
    t = '\n'.join(o); (Path(a.out).write_text(t) if a.out else print(t))
    if a.json: json.dump(res, open(a.json, 'w'), indent=1)
    print(', '.join(f'{k}: {sum(r["verdict"] == k for r in res)}' for k in ('SUPPORTED','NOT SPECIFIC','WEAK','NOT SUPPORTED','NOT TESTABLE','UNSCORABLE')))
if __name__ == '__main__':
    A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); S = A.add_subparsers(dest='cmd', required=True)
    p = S.add_parser('prepare'); p.add_argument('--text', required=True); p.add_argument('--coords'); p.add_argument('--title'); p.add_argument('--abstract'); p.add_argument('--out', required=True)
    s = S.add_parser('score'); s.add_argument('--reading', required=True); s.add_argument('--claims', required=True); s.add_argument('--space', default='MNI', choices=['MNI','TAL']); s.add_argument('--pmid'); s.add_argument('--json'); s.add_argument('--out'); s.add_argument('--force', action='store_true')
    a = A.parse_args(); (prepare if a.cmd == 'prepare' else score)(a)
