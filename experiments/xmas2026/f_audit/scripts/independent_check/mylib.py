"""Verifier's own loader and MKDA fit. Independent of f_audit/scripts."""
import json, re, collections, numpy as np, scipy.sparse as sp, nibabel as nib
from scipy.stats import norm
R='/home/user/autonima-results/projects/'; N='/home/user/neurometabench/data/nimads/'
W='/home/user/autonima-results/experiments/xmas2026/common/work/'
RUNS=dict(cue_reactivity="v1",decision_making="v1",dementia="v1",emotion_regulation_2022="v2",executive_function="v1",problem_solving="v1",social="v2",vbm_of_ptsd="v1",vbm_of_substance_use="v1")
import sys; sys.path.insert(0,'/home/user/autonima-results/scripts')
from benchmark_exclusions import is_excluded
def J(f): return json.load(open(f))
def one(a): return a[0] if isinstance(a,list) else a
def lib(f):
    d=np.load(f,allow_pickle=False); m=sp.csr_matrix((d['data'],d['indices'],d['indptr']),shape=tuple(d['shape'])).astype(np.float32); m.data[:]=1
    return m,{str(i):k for k,i in enumerate(d['ids'])}
class Run:
    def __init__(s,p,r=None):
        r=r or RUNS[p]; s.p=p; b=R+f'{p}/{r}/outputs/'
        ss=J(b+'nimads_studyset.json'); an=one(J(b+'nimads_annotation.json'))
        note={n['analysis']:n['note'] for n in an['notes']}
        ft=J(b+'fulltext_screening_results.json')['screening_results']
        s.dec={str(x['study_id']):x['decision'] for x in ft if x['decision']!='fulltext_incomplete'}
        s.conf={str(x['study_id']):x.get('confidence') for x in ft}
        g=J(N+f'{p}/merged/nimads_studyset.json'); ga=one(J(N+f'{p}/merged/nimads_annotation.json')); gn={n['analysis']:n['note'] for n in ga['notes']}
        s.mp,s.mi=lib(W+f'run_{p}__{r}.npz'); s.mg,s.gi=lib(W+f'gold_{p}.npz')
        s.pan=collections.defaultdict(list); s.nf={}
        for st in ss['studies']:
            for a in st['analyses']:
                if a['id'] in s.mi: s.pan[str(st['pmid'])].append(a['id']); s.nf[a['id']]=len(a['points'])
        s.note=note; s.gn=gn
        s.gan=collections.defaultdict(list); s.gpm={}
        for st in g['studies']:
            pms=tuple(sorted({x.strip() for x in str(st['id']).split(',')}))
            for a in st['analyses']:
                if a['id'] in s.gi: s.gan[pms].append(a['id'])
        m=J(R+p+'/nmb_mappings.json')['annotation_mappings']
        s.pairs=[(k,v) for k,v in m.items() if not is_excluded(p,k)]
    def target(s,gcol,pcol):
        """pipe: pmid->row idx (pipeline map); gold: tuple(pmids)->row idx (expert map)"""
        pipe={}
        for pm,A in s.pan.items():
            k=[s.mi[a] for a in A if s.note.get(a,{}).get(pcol) is True]
            if k: pipe[pm]=k
        gold={}
        for pms,A in s.gan.items():
            k=[s.gi[a] for a in A if s.gn.get(a,{}).get(gcol) is True]
            if k: gold[pms]=k
        return pipe,gold
def fitrows(*ms):
    ms=[m for m in ms if m.shape[0]]
    if not ms: return None
    n=sum(m.shape[0] for m in ms); c=sum(np.asarray(m.sum(0)).ravel() for m in ms).round().astype(int)
    q=np.concatenate([np.asarray(m.mean(1)).ravel() for m in ms]).astype(float)
    pm=np.ones(1)
    for x in q: pm=np.convolve(pm,[1-x,x])
    tail=np.clip(np.cumsum(pm[::-1])[::-1],np.finfo(float).tiny,1)
    return np.clip(norm.isf(tail),0,None)[c]
def r2(a,b):
    if a is None or b is None or a.std()==0 or b.std()==0: return 0.
    return float(np.corrcoef(a,b)[0,1]**2)
