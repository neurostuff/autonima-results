import sys,os,re,json,unicodedata
import pandas as pd
from lxml import etree
V='/tmp/claude-0/s/069681506837/scratchpad/verify_a/'; sys.path.insert(0,V+'copy/scripts')
from magpool import *
O=V+'pmc_xml/'
PR=etree.XMLParser(recover=True,resolve_entities=False,no_network=True)
def nm(s): return re.sub(r'[^a-z]','',unicodedata.normalize('NFKD',s or '').encode('ascii','ignore').decode().lower())
def auth(p):
    r=etree.parse(O+p+'.xml',PR).getroot(); a=set(); full={}
    for c in r.iter('contrib'):
        if c.getparent() is None: continue
        n=c.find('.//name')
        for n in c.iter('name'):
            s=n.findtext('surname'); g=n.findtext('given-names') or ''
            k=(nm(s),nm(g)[:1]); full[k]=f'{g} {s}'
    aff=[' '.join(''.join(x.itertext()).split()) for x in r.iter('aff')]
    ab=' '.join(''.join(x.itertext()) for x in r.iter('body'))
    return full,aff,ab,r.findtext('.//article-title') or ''.join(r.find('.//article-title').itertext())
E1,af1,b1,t1=auth('PMC4668237'); E2,af2,b2,t2=auth('PMC6177304'); print(t1,len(E1),'|',t2,len(E2),len(b1),len(b2))
E={**E1,**E2}
e=pd.read_csv(V+'copy/tables/estimates_scz.csv'); P=Pool(e,B_=10); ids=sorted(P.x.pmcid.unique()); td=pd.read_csv(V+'copy/tables/table_decisions_scz.csv'); site={i.split('|')[0]:s for i,s in zip(td.id,td.site)}
ov=e.drop_duplicates('pmcid').set_index('pmcid').enigma_overlap
rows=[]
for p in ids:
    a,af,b,t=auth(p); sh=[(a[k],E[k]) for k in a if k in E]
    rows.append((ov[p],p,len(a),'; '.join(f'{x} ~ {y}' for x,y in sh),(site.get(p) or '')[:70],t[:90], 'cort' if (P.x[P.x.pmcid==p].tissue=='cort').any() else 'sub'))
d=pd.DataFrame(rows,columns='tagged pmcid n_auth shared site title kind'.split()); d.to_csv(V+'overlap_authors.csv',index=False)
pd.set_option('display.width',250)
print('### tagged independent, shared authors'); 
for r in d[d.tagged==0].itertuples(): print(r.pmcid,r.kind,r.n_auth,'|',r.site,'|',r.title,'|| SHARED:',r.shared[:300])
print('### tagged overlap')
for r in d[d.tagged==1].itertuples(): print(r.pmcid,r.kind,r.n_auth,'|',r.site,'|| SHARED:',r.shared[:160])
open(V+'enigma_affs.txt','w').write('\n'.join(['=1']+af1+['=2']+af2)); open(V+'enigma_body.txt','w').write(b1+'\n=====\n'+b2)
