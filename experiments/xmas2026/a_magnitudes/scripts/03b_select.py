"""Header/caption rule for 'patients vs controls, regional statistics' + manual include/exclude (made on captions/headers only, no values read).
prints a compact list for triage; writes work/select_<k>.json"""
import json, sys, re, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent)); import regions as R, pointers, jats
B=jats.B
PAT={'scz':r'schizo|\bSZ\w*\b|\bSCZ\w*\b|\bSCH\b|\bSSD\b|\bFEP\w*\b|\bFES\w*\b|psychos|psychot|patient|\bPT\b|\bSCHZ|\bSP\b|\bEOS\b|\bAVH|\bSzP|\bTRS\b|\bcases?\b|\bPSY\b|\bprobands?\b|\bSC\b',
 'pd':r'parkinson|\bPD\w*\b|PD-|patient|\bcases?\b','mdd':r'depress|\bMDD\b|patient|\bcases?\b|\bMD\b|\bLLD\b|\bMDE\b','bd':r'bipolar|\bBD\w*\b|\bBP\w*\b|patient|\bcases?\b'}
CTL=re.compile(r'control|\bHCs?\b|\bHCS\b|\bNCs?\b|\bCN\b|\bCTL|\bCTR|healthy|\bCONs?\b|\bHVs?\b|\bHS\b|\bCTs?\b|\bNHS|comparison (subj|part)|\bCO\b|\bCS\b|\bnormal',re.I)
NO=re.compile(r'correlat|associat\w* (between|of|with)|regression|predict|classif|accuracy|segmentation time|dice|loadings?|heritab|genotyp|SNP|\ballele|longitudinal change|rate of change|annual|follow-?up|change (in|over)|post-?treatment|interaction|vertex|cluster|peak|MNI|talairach|surface area\b(?!.*thick)|gyrification|connectiv|asymmetr|mediation|polygenic|risk score|UHR|high.risk|sibling|relative|22q|odds|centrality|hub|network|nodal|structural covarian|diffusiv|anisotrop',re.I)
HEAD=re.compile(r'\br\b|\brho\b|correlation|beta (coef|weight)|\bOR\b|AUC|sensitivity|\bMNI|\bpeak|cluster size|\bx\b.*\by\b.*\bz\b|vertices',re.I)
MEAS=re.compile(r'volum|thick|mm|cm|cc\b|\bml\b|freesurfer|morphometr|subcortical',re.I)
def rule(t,k,title):
    G=t['grid']; hd=' '.join(' '.join(dict.fromkeys(r)) for r in G[:3]); cap=t['caption']
    P=pointers.auto(G); n=len(P); num=sum(1 for i in P if sum(bool(pointers.nums(x)) for x in G[i])>=2)
    col=t['axis'] and t['axis'][0]=='col'
    if NO.search(cap): return 'cap:'+NO.search(cap).group(0)
    if HEAD.search(hd): return 'head:'+HEAD.search(hd).group(0)[:20]
    if not CTL.search(cap+' '+hd): return 'noctl'
    if not re.search(PAT[k],cap+' '+hd,re.I): return 'nopat'
    if num<1 and not col: return 'nonum'
    if not MEAS.search(cap+' '+hd+' '+t['foot']+' '+title+' '+' '.join(r[0] for r in G[:30])): return 'nomeas'
    return 'OK'
def main(k):
    C=json.load(open(B/f'work/cand_{k}.json')); f=B/f'scripts/triage_{k}.json'; M=json.load(open(f)) if f.exists() else {'include':[],'exclude':[]}
    inc=set(M['include']); exc=set(M['exclude']); sel={}; new=[]
    for m in C:
        for t in m['tables']:
            i=f"{m['pmcid']}|{t['tid']}"; w='OK' if i in inc else rule(t,k,m['title'])
            if m['review'] or m['pmcid'] in exc or i in exc: w='excluded'
            t['why']=w
            if w=='OK': sel.setdefault(m['pmcid'],[]).append(t['tid']); 
            if w=='OK' and i not in inc: new.append((m,t))
    json.dump(sel,open(B/f'work/select_{k}.json','w'))
    if '-q' not in sys.argv:
        last=None
        for m,t in new:
            if m['pmcid']!=last: print(f"## {m['pmcid']} {m['year']} {m['title'][:115]}"); last=m['pmcid']
            G=t['grid']; print(f"  {t['tid'][-34:]} n{t['nreg']} {len(G)}x{len(G[0])}|{t['caption'][-110:]}||{';'.join(dict.fromkeys(x[:14] for x in G[0]+(G[1] if len(G)>1 else []) if x))[:100]}")
    print(k,'papers',len(sel),'tables',sum(map(len,sel.values())))
if __name__=='__main__': main(sys.argv[1])
