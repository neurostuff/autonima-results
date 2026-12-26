import sys,json,urllib.request,time,re,os
import xml.etree.ElementTree as ET
sys.path.insert(0,'scripts')
from magpool import *
e=pd.read_csv('tables/estimates_scz.csv'); P=Pool(e,B_=10); ids=sorted(P.x.pmcid.unique()); allids=sorted(e.pmcid.unique())
print(len(ids),len(allids))
O='/tmp/claude-0/s/069681506837/scratchpad/verify_a/pmc_xml/'; os.makedirs(O,exist_ok=True)
for p in ['PMC4668237','PMC6177304']+allids:
    f=O+p+'.xml'
    if os.path.exists(f) and os.path.getsize(f)>2000: continue
    u='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id='+p[3:]
    for t in range(4):
        try: b=urllib.request.urlopen(u,timeout=40).read(); open(f,'wb').write(b); break
        except Exception as ex: time.sleep(2)
    time.sleep(.4)
print(sum(os.path.getsize(O+x)>2000 for x in os.listdir(O)))
