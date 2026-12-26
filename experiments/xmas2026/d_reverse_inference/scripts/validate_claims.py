#!/usr/bin/env python3
"""Usage: validate_claims.py BATCH.txt OUTPUT.json   (stdlib only). Prints OK or a list of problems; exit 1 on problems."""
import json, re, sys
from pathlib import Path
H = Path(__file__).resolve().parent
def vocab(name):
    for d in (H, H/'kit'):
        if (d/name).exists(): return [l.split('\t')[0] for l in (d/name).read_text().splitlines()[1:] if l]
CON, REG = set(vocab('concepts.tsv')), set(vocab('regions.tsv'))
def norm(s):
    s = s.translate(str.maketrans({'“':'"','”':'"','‘':"'",'’':"'",'–':'-','—':'-','−':'-','\xa0':' '}))
    return re.sub(r'\s+', ' ', s).strip().lower()
def papers(txt):
    out = {}
    for blk in re.split(r'(?m)^=== PAPER ', txt)[1:]:
        pid = blk.split(' ===', 1)[0]; body, disc = blk.split('\nDISCUSSION\n', 1) if '\nDISCUSSION\n' in blk else (blk, blk)
        out[pid] = dict(paras={m.group(1): norm(m.group(2)) for m in re.finditer(r'(?m)^\[(D\d+)\] (.*)$', disc)}, peaks=set(re.findall(r'(?m)^(K\d+) \|', body)))
    return out
def check(batch, out):
    P = papers(Path(batch).read_text()); errs = []
    try: J = json.loads(Path(out).read_text())
    except Exception as e: return [f'not valid JSON: {e}'], 0
    if not isinstance(J, list): return ['top level must be a list with one object per paper'], 0
    got = [x.get('pid') for x in J]
    for p in P:
        if got.count(p) != 1: errs.append(f'{p}: expected exactly one object, found {got.count(p)}')
    n = 0
    for x in J:
        p = x.get('pid')
        if p not in P: errs.append(f'{p}: not in this batch'); continue
        if not isinstance(x.get('eligible'), bool): errs.append(f'{p}: eligible must be true/false')
        if x.get('eligible') is False and not x.get('ineligible_reason'): errs.append(f'{p}: give ineligible_reason')
        if not isinstance(x.get('designed_process'), str): errs.append(f'{p}: designed_process missing')
        for c in x.get('designed_concepts', ['?']):
            if c not in CON: errs.append(f'{p}: designed concept {c!r} not in list')
        seen = set()
        for i, c in enumerate(x.get('claims', []), 1):
            n += 1; t = f'{p} claim {i}'; q = norm(str(c.get('quote', ''))); para = P[p]['paras'].get(c.get('para'))
            if para is None: errs.append(f'{t}: para {c.get("para")!r} does not exist')
            elif not q or q not in para:
                w = [k for k, v in P[p]['paras'].items() if q and q in v]
                errs.append(f'{t}: quote not found verbatim in {c.get("para")}' + (f' (it is in {w[0]})' if w else ''))
            if not 4 <= len(q.split()) <= 25: errs.append(f'{t}: quote has {len(q.split())} words, need 4 to 25')
            if c.get('region_id') not in REG: errs.append(f'{t}: region_id {c.get("region_id")!r} not in list')
            if c.get('hemi') not in ('L', 'R', 'B', 'U'): errs.append(f'{t}: hemi must be L, R, B or U')
            for k in c.get('peak_ids', ['?']):
                if k not in P[p]['peaks']: errs.append(f'{t}: peak id {k!r} does not exist in this paper')
            if len(c.get('peak_ids', [])) > 8: errs.append(f'{t}: more than 8 peaks')
            cs = c.get('concepts')
            if not isinstance(cs, list) or len(cs) > 2: errs.append(f'{t}: concepts must be a list of 0 to 2 ids')
            else:
                for k in cs:
                    if k not in CON: errs.append(f'{t}: concept {k!r} not in list')
            for f in ('region_text', 'process_text'):
                if not c.get(f): errs.append(f'{t}: {f} missing')
            if c.get('strength') not in ('asserted', 'hedged', 'implied'): errs.append(f'{t}: strength must be asserted, hedged or implied')
            if c.get('direction') not in ('more', 'less', 'other'): errs.append(f'{t}: direction must be more, less or other')
            if 'finding' in c and c['finding'] not in ('increase', 'decrease', 'absent'): errs.append(f'{t}: finding must be increase, decrease or absent')
            for f in ('cited', 'decoder'):
                if not isinstance(c.get(f), bool): errs.append(f'{t}: {f} must be true/false')
            k = (c.get('region_id'), c.get('hemi'), str(c.get('region_text')).lower(), str(c.get('process_text')).lower())
            if k in seen: errs.append(f'{t}: duplicate of an earlier claim in this paper')
            seen.add(k)
    return errs, n
if __name__ == '__main__':
    e, n = check(sys.argv[1], sys.argv[2])
    if e: print('\n'.join(e)); print(f'{len(e)} problem(s)'); sys.exit(1)
    print(f'OK: {n} claims, all quotes found')
