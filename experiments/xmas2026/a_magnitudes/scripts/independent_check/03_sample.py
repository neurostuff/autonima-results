import pandas as pd,json,glob,re,os
A='/home/user/autonima-results/experiments/xmas2026/a_magnitudes/'
d=pd.read_csv('my_rows.csv'); d=d[d.g.notna()]
s=d.sample(25,random_state=4242); s.to_csv('sample25.csv',index=False)
T={}
for f in sorted(glob.glob(A+'work/batches/scz_*.json')):
    for t in json.load(open(f))['tables']: T[t['id']]=t
for i,(_,r) in enumerate(s.iterrows()):
    t=T[r.id]; g=t['grid']; p=json.loads(r.ptr); rr=[v[0] for v in p.values() if v]
    print(f"\n#### {i+1} {r.id} | {r.patients} vs {r.controls} n={r.n_pat}/{r.n_ctl} {r.region} {r.hemi} {r.measure} disp={r.disp} g={r.g:.2f} route={r.route} ptr={r.ptr}\n  cells {r.cells}")
    print('  CAP',(t.get('caption') or '')[:400].replace('\n',' ')); print('  FOOT',(t.get('foot') or '')[:400].replace('\n',' '))
    for k in range(0,min(4,min(rr))): print('   h',k,[f'c{j}={x[:40]}' for j,x in enumerate(g[k])])
    for k in sorted(set([max(0,min(rr)-1)]+rr)): print('   r',k,[f'c{j}={x[:40]}' for j,x in enumerate(g[k])])
