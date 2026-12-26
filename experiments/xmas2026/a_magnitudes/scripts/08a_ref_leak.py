"""Which papers cite an ENIGMA case-control paper (from the reference list, so number-only citations are caught), and in which sentences?
usage: 08a_ref_leak.py <disorder> [names regex] -> work/enigma_citations_<k>.txt (article sentences: stays in work/) ; prints counts"""
import sys,gzip,re,json,pathlib
from lxml import etree
B=pathlib.Path(__file__).resolve().parents[1]; k=sys.argv[1]; sel=json.load(open(B/f'work/select_{k}.json'))
RX=re.compile(r'ENIGMA|Enhancing Neuro|via the ENIGMA|2553 individuals|2028 healthy|4474|5080|subcortical brain volume abnormalities in 20|cortical brain abnormalities in 4474|Laansma|Virtual histology|2,?357',re.I); out=[]; n=0
for p in sel:
    f=B/f'work/xml/{p}.xml.gz'
    if not f.exists(): continue
    r=etree.fromstring(gzip.open(f).read(),etree.XMLParser(recover=True,resolve_entities=False,no_network=True)); ids={}
    for x in r.iter('{*}ref'):
        t=' '.join(' '.join(x.itertext()).split())
        if RX.search(t): ids[x.get('id')]=t[:150]
    if not ids: continue
    n+=1; out.append(f'\n#### {p}'); [out.append(f'   ref {i}: {t}') for i,t in ids.items()]
    for par in r.iter('{*}p'):
        hit=[x for x in par.iter('{*}xref') if any(i in (x.get('rid') or '').split() for i in ids)]
        if not hit: continue
        for x in hit: x.text='<<'+(x.text or '')+'>>'
        t=' '.join(' '.join(par.itertext()).split())
        for s in re.split(r'(?<=[\.\?!])\s+(?=[A-Z])',t):
            if '<<' in s: out.append('   - '+s[:420])
(B/f'work/enigma_citations_{k}.txt').write_text('\n'.join(out)); print(n,'of',len(sel),'papers cite an ENIGMA paper')
