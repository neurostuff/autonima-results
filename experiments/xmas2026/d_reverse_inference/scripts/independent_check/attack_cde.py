import sys; sys.dont_write_bytecode=True
sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_d/recompute'); from core import *
import re
z=np.load(OUT+'/L2.npz'); L,Lm,Lt,Lp,cidx,pid,tj,haspk=[z[k] for k in ('Lb','Lm','Lt','Lp','cidx','pid','tj','haspk')]; cl=[c for c in claims if c['concept'] in ci]; n=len(cl); g=np.arange(n); real=L[g,cidx]
X=L[:,cidx]; off=pid[:,None]!=pid[None]; u,inv=np.unique(pid,return_inverse=True); rng=np.random.default_rng(6); out={}
def cmpk(a,b): return (a>b+1e-9)+.5*(np.abs(a-b)<=1e-9)
def show(k,v): out[k]=v; print(f'{k:66s}',v,flush=True)
K=cmpk(real[:,None],X); fam=np.array([str(c['family']) for c in cl]); era=np.array([c['era'] for c in cl])
def sub_auc(s): k=(K*off)[np.ix_(s,s)]; d=off[np.ix_(s,s)].sum(1); return (k.sum(1)/d).mean()
W=(K*off).sum(1)/off.sum(1)
print('--- c'); cnt=np.bincount(inv); show('claims per paper: median, max, share from top 10 papers',[float(np.median(cnt)),int(cnt.max()),round(float(np.sort(cnt)[-10:].sum()/n),3)])
lop=np.array([sub_auc(pid!=p) for p in u]); show('leave-one-paper-out min,max',[lop.min().round(3),lop.max().round(3)])
lof={f:round(sub_auc(fam!=f),3) for f in np.unique(fam)}; show('leave-one-family-out min,max',[min(lof.values()),max(lof.values())]); print(lof)
pm=np.array([W[pid==p].mean() for p in u]); infl=np.array([(W[pid==p]-.5).sum() for p in u]); o=np.argsort(-infl)
show('drop 5 / 10 most helpful papers',[round(sub_auc(~np.isin(pid,u[o[:5]])),3),round(sub_auc(~np.isin(pid,u[o[:10]])),3)]); show('papers with mean win rate >.5',[int((pm>.5).sum()),len(u)])
fo=sorted(np.unique(fam),key=lambda f:-(W[fam==f]-.5).sum())[:3]; show('drop 3 most helpful families '+str(fo),round(sub_auc(~np.isin(fam,fo)),3))
# family heterogeneity: permute W residual blocks? use paper-block bootstrap Wald + permutation of family labels within claims
fs=[f for f in np.unique(fam) if len(set(pid[fam==f]))>=5]
def Q(w): m=np.array([w[fam==f].mean() for f in fs]); k=np.array([(fam==f).sum() for f in fs]); return (k*(m-(k*m).sum()/k.sum())**2).sum()
q0=Q(W); s=np.isin(fam,fs); qn=[]
for _ in range(4000): w=W.copy(); w[s]=rng.permutation(W[s]); qn.append(Q(w))
show('region-family differences, claim-level permutation p',float((np.array(qn)>=q0).mean()))
B=[]; 
for _ in range(2000):
    w=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))[inv]; B.append([(W*w)[fam==f].sum()/max(w[fam==f].sum(),1e-9) if w[fam==f].sum() else np.nan for f in fs])
Bm=np.array(B); Bm=Bm[np.isfinite(Bm).all(1)]; m=np.array([W[fam==f].mean() for f in fs]); V=np.cov(Bm.T); A=np.eye(len(fs))[:-1]-np.eye(len(fs))[1:]; q=A@m; wald=q@np.linalg.solve(A@V@A.T,q)
from scipy.stats import chi2; show('region-family Wald (paper bootstrap) chi2, df, p',[round(float(wald),1),len(fs)-1,round(float(chi2.sf(wald,len(fs)-1)),4)])
print('--- coder leak'); lit=np.array([any(re.search(r'\b'+re.escape(t)+r'\b',re.sub(r'[^a-z0-9 ]',' ',c['process_text'].lower())) for t in con.terms[k].split('|')) for c,k in zip(cl,cidx)])
show('concept term literally in authors words: n, AUC, ci',[int(lit.sum()),W[lit].mean().round(3),*boot(W[lit],pid[lit]).round(3)]); show('concept needed interpretation: n, AUC, ci',[int((~lit).sum()),W[~lit].mean().round(3),*boot(W[~lit],pid[~lit]).round(3)])
print('--- d'); 
def pool(Lx,cx,poolc,poolpid=None,own=None):
    r=[]; 
    for i in range(len(cx)):
        mk=poolc!=cx[i]
        if own is not None and poolpid is not None: mk&=poolpid!=own[i]
        r.append(cmpk(Lx[i,cx[i]],Lx[i,poolc[mk]]).mean())
    return np.array(r)
okm=np.isfinite(Lm[:,0]); Lmm,cm,pidm=Lm[okm],cidx[okm],pid[okm]
def bci(w,p=None,B=4000):
    if p is None: b=[w[rng.integers(0,len(w),len(w))].mean() for _ in range(B)]; return [w.mean().round(3),*np.percentile(b,[2.5,97.5]).round(3)]
    return [w.mean().round(3),*boot(w,p).round(3)]
tb=pool(Lt,tj,tj); show('textbook, masks, own null (README .964)',bci(tb)); show('textbook, masks, CLAIMS null',bci(pool(Lt,tj,cidx)))
cc=pool(Lmm,cm,cidx,pid,pidm); show('claims, masks, claims null (distinct)',bci(cc,pidm)); show('claims, masks, TEXTBOOK null',bci(pool(Lmm,cm,tj),pidm)); show('claims, peaks/masks, TEXTBOOK null',bci(pool(L,cidx,tj),pid))
tp=np.array([np.mean([cmpk(l[j],l[tj[tj!=j]]).mean() for l in Lp[i]]) for i,j in enumerate(tj)]); tpc=np.array([np.mean([cmpk(l[j],l[cidx[cidx!=j]]).mean() for l in Lp[i]]) for i,j in enumerate(tj)])
show('textbook, single random point, own null',bci(tp)); show('textbook, single random point, CLAIMS null',bci(tpc))
sp1=np.array([len(c['peaks_mni'])==1 for c in cl]); show('claims with exactly one peak, claims null',[int(sp1.sum())]+bci(pool(L[sp1],cidx[sp1],cidx,pid,pid[sp1]),pid[sp1]))
# same locations: the textbook process at the audited papers own peaks in textbook regions vs what authors claimed there
par={}; 
T_=pd.read_csv(D+"/scripts/textbook_pairs.tsv",sep="\t")
for r in T_.itertuples(): par.setdefault(r.region,[]).append((r.hemi,ci[r.concept]))
alias={'V1':'V1','anterior_insula':None}
A1,A2,ap=[],[],[]
for i,c in enumerate(cl):
    if c['peaks_mni'] and c['region_id'] in par:
        x=np.mean([p[0] for p in c['peaks_mni']]); h='L' if x<0 else 'R'; ks=[k for hh,k in par[c['region_id']] if hh in ('B',h)]
        if not ks: continue
        nul=cidx[pid!=pid[i]]; A1.append(np.mean([cmpk(L[i,k],L[i,nul[nul!=k]]).mean() for k in ks])); A2.append(cmpk(L[i,cidx[i]],L[i,nul[nul!=cidx[i]]]).mean()); ap.append(pid[i])
A1,A2,ap=map(np.array,(A1,A2,ap)); show(f'SAME PEAKS n={len(A1)} papers={len(set(ap))}: textbook process there',bci(A1,ap)); show('SAME PEAKS: what authors actually claimed there',bci(A2,ap)); show('  difference',bci(A1-A2,ap))
# fame
tbset={(r.region,ci[r.concept]) for r in T_.itertuples()}; ist=np.array([(c['region_id'],k) in tbset for c,k in zip(cl,cidx)]); show('claims that ARE a textbook pair: n, AUC',[int(ist.sum()),W[ist].mean().round(3)]); show('claims excluding textbook pairs',bci(W[~ist],pid[~ist]))
rep={}; 
for c,k in zip(cl,cidx): rep.setdefault((c['family'],k),set()).add(c['pid'])
nr=np.array([len(rep[(c['family'],k)]) for c,k in zip(cl,cidx)])
for a,b in ((1,1),(2,2),(3,99)): s=(nr>=a)&(nr<=b); show(f'claims whose family-process pair appears in {a}-{b} papers n={s.sum()}',bci(W[s],pid[s]))
tc=np.isin(cidx,tj); show(f'claims using a textbook concept n={tc.sum()}',bci(W[tc],pid[tc])); show(f'claims using other concepts n={(~tc).sum()}',bci(W[~tc],pid[~tc]))
s=tc&okm; w=np.full(n,np.nan); w[okm]=cc; show('  textbook concept, masks',bci(w[s],pid[s]))
print('--- e'); eras=sorted(set(era)); d=[]; 
Kf=K*off
for _ in range(3000):
    w=np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))[inv].astype(float); de=off@w; r=(Kf@w)/de; f=lambda e:(r*w)[era==e].sum()/w[era==e].sum(); d.append(f(eras[-1])-f(eras[0]))
d=np.array(d); est=W[era==eras[-1]].mean()-W[era==eras[0]].mean(); se=d.std(); show('era diff, SE, 95% CI, 90% CI',[est.round(3),se.round(4),*np.percentile(d,[2.5,97.5]).round(3),*np.percentile(d,[5,95]).round(3)]); show('min detectable diff at 80% / 50% power (two-sided .05)',[round(2.80*se,3),round(1.96*se,3)]); show('power to detect .03/.05/.10',[round(float(__import__("scipy.stats").stats.norm.sf(1.96-x/se)+__import__("scipy.stats").stats.norm.cdf(-1.96-x/se)),2) for x in (.03,.05,.1)])
P={x['pid']:x for x in sample}; yr=np.array([int(P[p]['date'][:4]) for p in pid]); show('era: own paper in corpus by era',{e:int(sum(exrow(p) is not None for p in set(pid[era==e]))) for e in eras})
eq=[np.mean([W[pid==p].mean() for p in set(pid[era==e])]).round(3) for e in eras]; show('era AUC equal weight per paper',eq)
sl=[]; 
for _ in range(2000): i=np.concatenate([np.where(pid==p)[0] for p in rng.choice(u,len(u))]); sl.append(np.polyfit(yr[i],W[i],1)[0]*10)
show('AUC change per decade, CI',[round(float(np.polyfit(yr,W,1)[0]*10),3),*np.percentile(sl,[2.5,97.5]).round(3)])
json.dump(out,open(OUT+'/attack_cde.json','w'),indent=1,default=float)
