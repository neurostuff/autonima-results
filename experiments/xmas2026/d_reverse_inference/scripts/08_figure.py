"""One figure: (A) location-specificity AUC with nulls and splits, (B) linter verdicts for textbook, real and shuffled pairs."""
import json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = Path(__file__).resolve().parents[1]; r = json.load(open(D/'tables'/'results.json')); t = json.load(open(D/'tables'/'tool_calibration.json')); p = json.load(open(D/'tables'/'positive_control.json')); rb = r['robustness']
INK, SEC, GRID, BASE, BLUE = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#257de0'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'text.color': INK, 'axes.labelcolor': SEC, 'xtick.color': SEC, 'ytick.color': INK})
rows = [('28 textbook pairs (positive control)', [p['auc'], *p['ci']], 0), None, (f"All {r['n_claims']} claims (primary result)", r['AUC_primary'], 1), ('Against processes of the same kind only', r['AUC_within_domain_distinct'], 0), ("Claims outside the task's own domain", rb['process_outside_designed_domain']['AUC'], 0), ('Equal weight per paper', rb['equal_weight_per_paper']['AUC'], 0), None] + [(f"Papers from {k.replace('-', ' to ')}", v['AUC'], 0) for k, v in r['era'].items()]
fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw=dict(width_ratios=[1.18, 1], wspace=.42)); y = 0; ty, tl = [], []
for q in rows:
    if q is None: y -= .55; continue
    n, (m, lo, hi), main = q; c = BLUE if main else SEC; a.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle='round', zorder=2); a.plot(m, y, 'o', ms=9 if main else 8, color=c, mec='white', mew=1.5, zorder=3)
    a.text(hi+.012, y, f'{m:.2f}', va='center', color=INK, fontweight='bold' if main else 'normal'); ty.append(y); tl.append(n); y -= 1
a.axvline(.5, color=INK, lw=1, ls=(0, (3, 3)), zorder=1); a.text(.505, .62, 'no information', color=SEC, fontsize=8.5, va='center'); a.set_yticks(ty, tl); a.set_xlim(.45, 1.06); a.set_ylim(y+.4, 1); a.set_xticks([.5, .6, .7, .8, .9, 1]); a.grid(axis='x', color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
a.set_xlabel('Chance that the claimed process beats another\nclaimed process at the same location (AUC, 95% interval)')
[s.set_visible(False) for s in a.spines.values()]; [s.set_visible(False) for s in b.spines.values()]
a.set_title('Real claims beat shuffled ones, but only modestly', loc='left', fontsize=11, fontweight='bold', pad=10)
cols = {'SUPPORTED': '#0e3d7e', 'NOT SPECIFIC': '#519ced', 'NOT SUPPORTED': '#dcdcdc'}; names = {'SUPPORTED': 'Supported', 'NOT SPECIFIC': 'Elevated, not specific', 'NOT SUPPORTED': 'Not supported'}
for i, (k, lab) in enumerate([('textbook', '28 textbook\npairs'), ('real', "543 real\nclaims"), ('shuffled', 'Shuffled\nclaims')]):
    src = {'textbook': {v: t[v]['textbook'] for v in ('SUPPORTED', 'NOT SPECIFIC', 'WEAK', 'NOT SUPPORTED')}, 'real': t['real_on_atlas_masks'], 'shuffled': t['shuffled_on_atlas_masks']}[k]; g = src.get; w = {'SUPPORTED': g('SUPPORTED'), 'NOT SPECIFIC': g('NOT SPECIFIC')+g('WEAK'), 'NOT SUPPORTED': g('NOT SUPPORTED')}; x = 0
    for v, z in w.items():
        if z <= 0: continue
        b.barh(-i, z, left=x, height=.52, color=cols[v], edgecolor='white', lw=2); lab_c = 'white' if v == 'SUPPORTED' else INK
        if z >= .04: b.text(x+z/2, -i, f'{z:.0%}', ha='center', va='center', color=lab_c)
        else: b.text(x+z/2, -i+.36, f'{z:.0%}', ha='center', va='center', color=INK, fontsize=8.5)
        x += z
b.set_yticks([0, -1, -2], ['28 textbook\npairs', "543 real\nclaims", 'Shuffled\nclaims']); b.set_xlim(0, 1); b.set_ylim(-2.6, .75); b.set_xticks([]); b.tick_params(length=0)
b.legend([plt.Rectangle((0, 0), 1, 1, color=cols[v]) for v in cols], [names[v] for v in cols], loc='upper center', bbox_to_anchor=(.46, -.01), ncol=3, frameon=False, fontsize=9, handlelength=1, handleheight=1, columnspacing=1.4); b.text(0, .5, 'All three rows scored on whole-region masks', color=SEC, fontsize=8.5)
b.set_title('Few claims get specific support from the record', loc='left', fontsize=11, fontweight='bold', pad=10)
fig.savefig(D/'figures'/'reverse_inference_audit.png', dpi=180, bbox_inches='tight', facecolor='white')
