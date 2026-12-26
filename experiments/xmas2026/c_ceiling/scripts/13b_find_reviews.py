"""PubMed searches for open-access meta-analyses of the same questions as the benchmark; candidates to work/same_topic_reviews.json."""
from pathlib import Path
import json,sys,time,urllib.parse,urllib.request
def get(u,p):
    r=urllib.request.Request("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"+u,data=urllib.parse.urlencode(p).encode(),headers={"User-Agent":"python-urllib"}); time.sleep(1.2)
    return json.loads(urllib.request.urlopen(r,timeout=60).read())
Q={"ptsd_vbm":'(PTSD[ti] OR "posttraumatic stress"[ti] OR "post-traumatic stress"[ti]) AND (meta-analy*[ti]) AND ("voxel-based"[tiab] OR "gray matter"[tiab] OR "grey matter"[tiab]) AND "pubmed pmc open access"[filter]',
"reapp":'(reappraisal[ti] OR "emotion regulation"[ti]) AND meta-analy*[ti] AND (fMRI[tiab] OR neuroimaging[tiab] OR neural[ti]) AND "pubmed pmc open access"[filter]',
"smoking":'(smok*[ti] OR nicotine[ti] OR cigarette*[ti] OR tobacco[ti]) AND meta-analy*[ti] AND ("gray matter"[tiab] OR "grey matter"[tiab] OR "voxel-based"[tiab]) AND "pubmed pmc open access"[filter]',
"alcohol":'(alcohol*[ti]) AND meta-analy*[ti] AND ("gray matter"[tiab] OR "grey matter"[tiab] OR "voxel-based"[tiab]) AND "pubmed pmc open access"[filter]',
"wm":'("working memory"[ti] OR "n-back"[ti]) AND meta-analy*[ti] AND (fMRI[tiab] OR neuroimaging[tiab]) AND "pubmed pmc open access"[filter]',
"cue":'("cue reactivity"[ti] OR craving[ti] OR "cue-reactivity"[ti] OR "food cues"[tiab]) AND meta-analy*[ti] AND (fMRI[tiab] OR neuroimaging[tiab]) AND "pubmed pmc open access"[filter]',
"math":'(math*[ti] OR arithmetic[ti] OR calculation[ti] OR number[ti] OR numerical[ti]) AND meta-analy*[ti] AND (fMRI[tiab] OR neuroimaging[tiab]) AND "pubmed pmc open access"[filter]',
"risky":'(risk*[ti] OR ambigu*[ti] OR uncertain*[ti] OR gambling[ti]) AND (decision*[tiab]) AND meta-analy*[ti] AND (fMRI[tiab] OR neuroimaging[tiab]) AND "pubmed pmc open access"[filter]',
"inhib":'(inhibition[ti] OR "stop-signal"[ti] OR "go/no-go"[tiab] OR "cognitive control"[ti]) AND meta-analy*[ti] AND (fMRI[tiab] OR neuroimaging[tiab]) AND "pubmed pmc open access"[filter]'}
out={}
for k,q in Q.items():
    ids=get("esearch.fcgi",dict(db="pubmed",term=q,retmode="json",retmax=40))["esearchresult"]["idlist"]
    if not ids: print(k,0); continue
    r=get("esummary.fcgi",dict(db="pubmed",id=",".join(ids),retmode="json"))["result"]
    print("##",k,len(ids))
    for u in ids:
        pmc=[a["value"] for a in r[u]["articleids"] if a["idtype"]=="pmc"]; out.setdefault(k,[]).append(dict(pmid=u,pmc=pmc,title=r[u]["title"],year=r[u]["pubdate"][:4]))
        print(u,r[u]["pubdate"][:4],r[u]["sortfirstauthor"],pmc,r[u]["title"][:130])
json.dump(out,open(Path(__file__).resolve().parents[1]/"work/same_topic_reviews.json","w"))
