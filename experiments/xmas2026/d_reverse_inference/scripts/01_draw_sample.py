"""Reproducible random draw of PMC open-access task-fMRI papers, stratified by era.
PubMed query -> all PMIDs per era -> seeded shuffle -> PMCID -> S3 full-text XML -> mechanical filters.
Everything third-party goes to work/ (gitignored)."""
import json, random, re, time, sys, os
import urllib.request, urllib.parse
from pathlib import Path
from lxml import etree
D = Path(__file__).resolve().parents[1]; W = D/'work'; (W/'xml').mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(D/'scripts')); from jats import parse_article
SEED = 20261225; PER_ERA = 40; HELDOUT = 1
ERAS = {'2006-2012': '2006:2012', '2013-2018': '2013:2018', '2019-2026': '2019:2026'}
Q = ('(fMRI[tiab] OR "functional magnetic resonance imaging"[tiab] OR "functional MRI"[tiab]) AND '
     '(task[tiab] OR tasks[tiab] OR paradigm[tiab] OR stimuli[tiab]) AND humans[mh] AND "pubmed pmc open access"[filter] '
     'NOT (review[pt] OR meta-analysis[pt] OR "meta-analysis"[ti] OR review[ti] OR "resting-state"[ti]) AND {}[pdat]')
E = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'; S3 = 'https://pmc-oa-opendata.s3.amazonaws.com/'
def get(url, data=None, tries=4):
    for i in range(tries):
        try:
            r = urllib.request.Request(url, data=data, headers={'User-Agent': 'python-urllib/3'})
            return urllib.request.urlopen(r, timeout=60).read()
        except Exception as ex:
            err = ex; time.sleep(2*(i+1))
    raise err
def eutil(name, **p):
    time.sleep(1.1); return get(E+name, urllib.parse.urlencode(p).encode())
def fetch_xml(pmcid):
    f = W/'xml'/f'{pmcid}.xml'
    if f.exists(): return f.read_bytes()
    lst = get(f'{S3}?list-type=2&prefix={pmcid}.').decode()
    keys = re.findall(r'<Key>(PMC\d+\.\d+/PMC\d+\.\d+\.xml)</Key>', lst)   # main article only, not supplementary xml
    if not keys: return None
    keys.sort(key=lambda k: int(re.search(r'\.(\d+)/', k).group(1)))
    b = get(S3+urllib.parse.quote(keys[-1])); f.write_bytes(b); return b
frame = W/'frame.json'
if not frame.exists():
    out = {}
    for era, rng in ERAS.items():
        ids = json.loads(eutil('esearch.fcgi', db='pubmed', term=Q.format(rng), retmax=9999, retmode='json'))['esearchresult']['idlist']
        out[era] = sorted(ids, key=int)
    frame.write_text(json.dumps(out))
frame = json.loads(frame.read_text())
flow, chosen = {}, []
for era, ids in frame.items():
    rnd = random.Random(f'{SEED}-{era}'); order = ids[:]; rnd.shuffle(order)
    fl = dict(frame=len(ids), screened=0, no_pmcid=0, no_xml=0, not_research=0, no_discussion=0, too_few_peaks=0, kept=0); n = 0
    cachef = W/f'summ_{era}.json'; summ = json.loads(cachef.read_text()) if cachef.exists() else {}
    for i, pmid in enumerate(order):
        if n >= PER_ERA+HELDOUT: break
        if pmid not in summ:
            r = json.loads(eutil('esummary.fcgi', db='pubmed', id=','.join(order[i:i+100]), retmode='json'))['result']
            for p in r['uids']:
                a = {x['idtype']: x['value'] for x in r[p].get('articleids', [])}
                summ[p] = dict(pmcid=a.get('pmc'), doi=a.get('doi'), date=r[p].get('sortpubdate'), title=r[p].get('title'), ptype=r[p].get('pubtype'))
            cachef.write_text(json.dumps(summ))
        s = summ.get(pmid, {}); fl['screened'] += 1
        if not s.get('pmcid'): fl['no_pmcid'] += 1; continue
        x = fetch_xml(s['pmcid'])
        if x is None: fl['no_xml'] += 1; continue
        art = parse_article(x)
        if art['article_type'] not in ('research-article', 'brief-report', 'rapid-communication'): fl['not_research'] += 1; continue
        if len(' '.join(art['discussion']).split()) < 200: fl['no_discussion'] += 1; continue
        if len(art['peaks']) < 3: fl['too_few_peaks'] += 1; continue
        fl['kept'] += 1; n += 1
        art.update(pmid=pmid, pmcid=s['pmcid'], doi=s['doi'], date=s['date'], era=era, draw=n, role='audit' if n <= PER_ERA else 'heldout')
        chosen.append(art)
    flow[era] = fl; print(era, fl, flush=True)
(W/'sample.json').write_text(json.dumps(chosen, indent=1))
(D/'tables').mkdir(exist_ok=True); (D/'tables'/'sampling_flow.json').write_text(json.dumps(dict(seed=SEED, query=Q, flow=flow), indent=1))
