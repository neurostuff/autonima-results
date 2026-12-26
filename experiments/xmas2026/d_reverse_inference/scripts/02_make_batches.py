"""Anonymous paper ids, compact reading files, and coder batches (6 primary, 2 blind second coders, 1 held-out)."""
import json, random
from pathlib import Path
D = Path(__file__).resolve().parents[1]; W = D/'work'
a = json.load(open(W/'sample.json')); rnd = random.Random(20261225)
audit = [x for x in a if x['role'] == 'audit']; held = [x for x in a if x['role'] == 'heldout']
rnd.shuffle(audit)
for i, x in enumerate(audit, 1): x['pid'] = f'P{i:03d}'
for i, x in enumerate(held, 1): x['pid'] = f'H{i}'
def render(x):
    o = [f"=== PAPER {x['pid']} ===", 'TITLE: '+x['title'], 'ABSTRACT: '+x['abstract'], '',
         'PEAKS (id | table | nearest heading | row label | x y z)']
    prev = {}
    for k, p in enumerate(x['peaks'], 1):
        p['id'] = f'K{k}'; lab = p['label']
        if p['src'] != 'text':
            if lab: prev[p['src']] = lab
            elif prev.get(p['src']): lab = '(no label; last label above: '+prev[p['src']]+')'
        if k <= 160: o.append(f"K{k} | {p['src']} | {p['ctx']} | {lab} | {' '.join(f'{v:g}' for v in p['xyz'])}")
    for t, c in x['captions'].items(): o.append(f'{t} caption: {c[:220]}')
    o += ['', 'DISCUSSION'] + [f'[D{j}] {p}' for j, p in enumerate(x['discussion'], 1) if p]
    return '\n'.join(o)+'\n\n'
(W/'batches').mkdir(exist_ok=True); (W/'batches_second').mkdir(exist_ok=True); (W/'texts').mkdir(exist_ok=True)
for x in audit+held: (W/'texts'/f"{x['pid']}.txt").write_text(render(x))
prim = [audit[i::6] for i in range(6)]; man = {}
for b, xs in enumerate(prim, 1):
    (W/'batches'/f'primary_{b}.txt').write_text(''.join(render(x) for x in xs)); man[f'primary_{b}'] = [x['pid'] for x in xs]
dbl = []
for era in sorted({x['era'] for x in audit}): dbl += rnd.sample(sorted([x for x in audit if x['era'] == era], key=lambda x: x['pid']), 8)
rnd.shuffle(dbl)
for b in (1, 2):
    xs = dbl[b-1::2]; (W/'batches_second'/f'second_{b}.txt').write_text(''.join(render(x) for x in xs)); man[f'second_{b}'] = [x['pid'] for x in xs]
(W/'batches'/'heldout.txt').write_text(''.join(render(x) for x in held)); man['heldout'] = [x['pid'] for x in held]
json.dump(audit+held, open(W/'papers.json', 'w'), indent=1); json.dump(man, open(W/'manifest.json', 'w'), indent=1)
for k, v in man.items(): print(k, len(v))
