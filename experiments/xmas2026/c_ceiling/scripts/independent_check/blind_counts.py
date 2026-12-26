import json, csv, yaml, collections
from pathlib import Path
R=Path('/home/user/autonima-results'); N=Path('/home/user/neurometabench')
import sys; sys.path.insert(0,str(R/'scripts'))
from benchmark_exclusions import is_excluded
cat=yaml.safe_load((R/'run_categories.yaml').read_text())['projects']
for r in csv.DictReader(open(N/'data/selected_targets.csv')):
    p,t=r['project'],r['target']
    if is_excluded(p,t): continue
    g=N/f'data/nimads/{p}/merged'; ss=json.load(open(g/'nimads_studyset.json')); an=json.load(open(g/'nimads_annotation.json')); an=an[0] if isinstance(an,list) else an
    a2s={str(a['id']):str(s['id']) for s in ss['studies'] for a in s['analyses']}
    e=[a2s[str(n['analysis'])] for n in an['notes'] if n['note'].get(t) is True]
    run=cat[p]['canonical']['best']; col=json.load(open(R/f'projects/{p}/nmb_mappings.json'))['annotation_mappings'][t]
    o=R/f'projects/{p}/{run}/outputs'; ps=json.load(open(o/'nimads_studyset.json')); pa=json.load(open(o/'nimads_annotation.json')); pa=pa[0] if isinstance(pa,list) else pa
    pa2s={str(a['id']):str(s['id']) for s in ps['studies'] for a in s['analyses']}
    q=[pa2s[str(n['analysis'])] for n in pa['notes'] if n['note'].get(col) is True]
    E,Q=set(e),set(q); print(p[:18],t[:30],run,'E',len(E),len(e),'nonpmid',sum(not x.isdigit() for x in E),'P',len(Q),len(q),'k',len(E&Q))
