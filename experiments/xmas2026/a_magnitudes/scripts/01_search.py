"""Search PMC (title term + full-text method term) and PubMed (title/abstract, PMC-OA filter), union to PMCIDs.
PMC does not index an [Abstract] field (it silently expands to All Fields), hence the two routes."""
import json, time, urllib.parse, urllib.request, sys, pathlib
B = pathlib.Path(__file__).resolve().parents[1]; W = B/'work'; W.mkdir(exist_ok=True)
E='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
STR_PMC=('(freesurfer OR desikan OR "subcortical volumes" OR "hippocampal volume" OR "hippocampal volumes" OR "hippocampus volume" OR "cortical thickness" '
         'OR "caudate volume" OR "amygdala volume" OR "thalamic volume" OR "thalamus volume" OR "putamen volume")')
STR_PM=('(freesurfer[tiab] OR "cortical thickness"[tiab] OR ((volume[tiab] OR volumes[tiab] OR volumetric[tiab]) AND (hippocampus[tiab] OR hippocampal[tiab] OR amygdala[tiab] '
        'OR thalamus[tiab] OR thalamic[tiab] OR caudate[tiab] OR putamen[tiab] OR pallidum[tiab] OR accumbens[tiab] OR striatum[tiab] OR striatal[tiab] OR "basal ganglia"[tiab] OR subcortical[tiab])))')
D={'scz':(['schizophrenia','schizophrenic','psychosis','psychotic','schizoaffective'],'(schizophrenia[tiab] OR schizophrenic[tiab] OR psychosis[tiab] OR psychotic[tiab])'),
   'pd':(["parkinson","parkinson's","parkinsonian"],"(parkinson[tiab] OR parkinson's[tiab])"),
   'mdd':(['"major depressive"','"major depression"','depression','depressed','MDD'],'("major depressive"[tiab] OR "major depression"[tiab] OR "depressive disorder"[tiab] OR "depressed patients"[tiab])'),
   'bd':(['bipolar','mania'],'(bipolar[tiab])')}
def call(ep,**p):
    d=urllib.parse.urlencode(p).encode()
    for k in range(7):
        try:
            time.sleep(1.2); return json.load(urllib.request.urlopen(urllib.request.Request(E+ep,d,{'User-Agent':'python-client'}),timeout=60))
        except Exception as e: print('retry',str(e)[:80]); time.sleep(3+4*k)
    raise SystemExit('failed')
log={}
for k in (sys.argv[1:] or D):
    t,ab=D[k]
    q1='('+' OR '.join(f'{x}[Title]' for x in t)+f') AND {STR_PMC} AND ("open access"[filter] OR "author manuscript"[filter])'
    r1=call('esearch.fcgi',db='pmc',term=q1,retmode='json',retmax=9999)['esearchresult']
    q2=f'{ab} AND {STR_PM} AND "pubmed pmc"[filter]'
    r2=call('esearch.fcgi',db='pubmed',term=q2,retmode='json',retmax=9999)['esearchresult']
    pm=r2['idlist']; m={}
    for i in range(0,len(pm),400):
        s=call('esummary.fcgi',db='pubmed',id=','.join(pm[i:i+400]),retmode='json')['result']
        for u in s['uids']:
            for a in s[u].get('articleids',[]):
                if a['idtype']=='pmc': m[u]=a['value']
    a={'PMC'+i for i in r1['idlist']}; b=set(m.values()); ids=sorted(a|b)
    json.dump(ids,open(W/f'ids_{k}.json','w'))
    log[k]=dict(pmc_query=q1,pmc_count=int(r1['count']),pubmed_query=q2,pubmed_count=int(r2['count']),pubmed_with_pmcid=len(b),both=len(a&b),union=len(ids)); print(k,{x:y for x,y in log[k].items() if 'query' not in x},flush=True)
p=B/'tables/search_log.json'; old=json.load(open(p)) if p.exists() else {}; old.update(log); json.dump(old,open(p,'w'),indent=1)
