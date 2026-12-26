"""Rule-based filter: tables with >=2 regional labels + case-control statistics on volume/thickness. Writes work/cand_<k>.json."""
import json, sys, re, pathlib
from collections import Counter
sys.path.insert(0,str(pathlib.Path(__file__).parent))
import jats, supp, regions as R
WORDS=re.compile(r'hippocamp|amygdal|caudate|putamen|thalam|pallid|accumb|fusiform|precuneus|cuneus|entorhinal|lingual|insula|supramarginal|pericalcarine|paracentral|postcentral|precentral|(superior|middle|inferior) ?(temporal|parietal|frontal)|orbitofrontal|cingulate|occipital|bankssts',re.I)
def regcount(t): return len(WORDS.findall(t))
B=jats.B
COORD=re.compile(r'\bMNI\b|talairach|\bpeak\b|coordinates?\b|\bcluster size',re.I)
MEAS=re.compile(r'volum|thick|mm\s*\^?3|mm\^?3|\bcm\s*\^?3|\bmL\b|\bmm\b|morphometr|freesurfer|subcortical|surface area',re.I)
BADT=re.compile(r'connectivity|activation|\bFA\b|fractional anisotropy|diffusivity|\bBOLD\b|perfusion|\bCBF\b|receptor|binding|expression|GABA|glutamate|SUVR?\b|ALFF|ReHo|heritab|power spect|QSM|susceptib|R2\*|kurtosis|metabolite|microbio|myelin|oscillat|\bmice\b|\brats?\b|gyrification',re.I)
CORR=re.compile(r'correlat|regression|association|predict|classif|accuracy|feature|heritab|loading',re.I)
GRP={'scz':r'schizo|\bSZ\b|\bSCZ\b|\bSCH\b|\bSCZs\b|\bSZs\b|\bSSD\b|\bFEP\b|\bFES\b|psychos|psychot|patient|\bcase|\bPT\b|\bSZP',
     'pd':r'parkinson|\bPD\b|patient|\bcase|PD-|\bPDs\b','mdd':r'depress|\bMDD\b|patient|\bcase|\bMD\b|\bLLD\b','bd':r'bipolar|\bBD\b|\bBP\b|patient|\bBD-?I|\bcase'}
CTL=re.compile(r'control|\bHC\b|\bHCs\b|\bHCS\b|\bNC\b|\bCN\b|\bCTL|\bCTR|healthy|\bCON\b|\bHV|\bNCs\b|\bCO\b|\bHS\b|\bCT\b|comparison|normal|\bHCP?\b',re.I)
STAT=re.compile(r'\bSD\b|\bSE\b|\bSEM\b|±|\bt\b|\bF\b|\bd\b|\bg\b|cohen|effect size|p[\s-]?val|\bp\b|\bz\b|mean',re.I)
REVIEW=re.compile(r'meta-?analy|systematic review|mendelian|\bENIGMA\b',re.I)
def regs_axis(G,head):
    rows=[]; best=(0,None)
    for c in range(min(4,len(G[0]))):
        s={R.norm(r[c]) for r in G if R.norm(r[c])[0]}
        raw=sum(1 for r in G if R.norm(r[c])[0])
        if len(s)>best[0]: best=(len(s),('row',c,raw))
    for i in range(min(5,len(G))):
        s={R.norm(x) for x in G[i] if R.norm(x)[0]}
        if len(s)>best[0]: best=(len(s),('col',i,len(s)))
    return best
def run(k):
    ids=json.load(open(B/f'work/ids_{k}.json')); out=[]; C=Counter(); g=re.compile(GRP[k],re.I)
    for q,p in enumerate(ids):
        if q%300==0: print(k,q,len(out),flush=True)
        f=jats.X/f'{p}.xml.gz'
        if not f.exists(): C['no xml']+=1; continue
        try: r=jats.load(p); T=jats.tables(r)
        except Exception as e: C['parse error']+=1; continue
        C['parsed']+=1
        sd=B/'work/supp'/p
        if sd.exists():
            ST=supp.load(sd,regcount); C['supp tables']+=sum('grid' in t for t in ST); C['supp file errors']+=sum('error' in t for t in ST)
            T=T+[t for t in ST if 'grid' in t and t['grid']]
        if not T: C['no tables']+=1; continue
        keep=[]; ti=jats.txt(jats.first(r,'//*[local-name()="article-meta"]//*[local-name()="article-title"]'))
        for t in T:
            G=t['grid']; hd=' '.join(' '.join(x) for x in G[:max(3,min(t['head'],6))]); al=t['caption']+' '+hd+' '+t['foot']
            n,ax=regs_axis(G,t['head'])
            allr=bool(re.search(r"hippocamp|amygdal|caudate|putamen|thalam|pallid|accumb",str(G),re.I))
            if n<2 and not (allr and re.search(r'volum',t['caption']+' '+hd,re.I)): continue
            C['tables with regions']+=1
            flat=' '.join(' '.join(x) for x in G[:40])
            if re.search(r'\b(x|y|z)\b.*\b(y|z)\b',hd) and COORD.search(al): continue
            if BADT.search(t['caption']+' '+hd): continue
            if not MEAS.search(al+' '+flat+' '+ti): continue
            if not STAT.search(al): continue
            if not (g.search(al+' '+flat[:400]+' '+ti) or CTL.search(al)): continue
            C['tables kept']+=1; C['supp tables kept']+='#' in t['tid']; t['nreg']=n; t['axis']=ax; t['corr']=bool(CORR.search(t['caption'])); keep.append(t)
        if keep:
            m=jats.meta(r); m.update(pmcid=p,review=bool(REVIEW.search(m['title'])),tables=keep); out.append(m); C['papers kept']+=1
    json.dump(out,open(B/f'work/cand_{k}.json','w')); print(k,dict(C),flush=True)
    pth=B/'tables/prefilter_counts.json'; o=json.load(open(pth)) if pth.exists() else {}; o[k]=dict(C); json.dump(o,open(pth,'w'),indent=1)
if __name__=='__main__':
    for k in sys.argv[1:]: run(k)
