"""Own random-merge test for rule (a), three pair sets: all confirmed; without the pairs found through coordinates; explicit statement only. No ids printed."""
from core import *; import pickle, networkx as nx
from scipy.stats import norm, binomtest
B=Path("/home/user/autonima-results/experiments/xmas2026/b_overlap"); T=pd.read_csv(N/"selected_targets.csv"); rng=np.random.default_rng(3); D=1000
S=pd.read_csv(B/"work/pairs/study_pairs.csv",dtype=str); S=S[S.level.astype(float)==3]; W=pd.read_csv(B/"tables/within_paper_groups.csv",dtype=str)
CO={tuple(sorted(x[1:])) if len(x)==3 else tuple(sorted(x)) for x in json.loads((B/"work/pairs/third_read.json").read_text())["found_by_coordinates"]}
A=pd.read_csv(B/"work/pairs/adjudicated_pairs.csv",dtype=str); EX={(r.project,*sorted((r.entry_a,r.entry_b))) for r in A.itertuples() if r.basis=="explicit_statement" and r.confidence=="confirmed"}
S["key"]=[(p,*sorted((a,b))) for p,a,b in zip(S.project,S.study_a,S.study_b)]; S["coord"]=[k[1:] in CO for k in S.key]; S["expl"]=[k in EX for k in S.key]
print("confirmed study pairs",len(S),"found via coordinates",int(S.coord.sum()),"explicit",int(S.expl.sum()))
def zmap(cnt,pr):
    h=np.ones(1)
    for q in pr: h=np.convolve(h,[1-q,q])
    t=np.clip(np.cumsum(h[::-1])[::-1],1e-300,1); return np.clip(norm.isf(t),0,None)[cnt]
out=[]
for _,t in T.iterrows():
    ss=json.loads((N/f"nimads/{t.project}/merged/nimads_studyset.json").read_text())
    from nimare.nimads import Studyset
    from nimare.utils import mm2vox
    an=json.loads((N/f"nimads/{t.project}/merged/nimads_annotation.json").read_text()); an=an[0] if isinstance(an,list) else an; keep={n["analysis"] for n in an["notes"] if n["note"].get(t.target) is True}
    pg=dict(zip(W[W.project==t.project].analysis_id,W[W.project==t.project].paper_group)); st=[]
    for s in ss["studies"]:
        a=[dict(x,name=x["id"],points=[dict(p,space=p.get("space") or "MNI") for p in x["points"]]) for x in s["analyses"] if x["id"] in keep and x["points"]]
        if a: st.append(dict(s,name=s["id"],analyses=a))
    c=Studyset(dict(id="t",name="t",studies=st),target="mni152_2mm").coordinates; ijk=mm2vox(c[["x","y","z"]].values.astype(float),AFF).astype(int); grp=c.contrast_id.map(pg).values; sid=c.study_id.values
    names=list(dict.fromkeys(grp)); first={}; [first.setdefault(s,g) for s,g in zip(sid,grp)]
    R=[row(ijk[grp==g]) for g in names]; ix={g:i for i,g in enumerate(names)}; pr=np.array([len(r) for r in R])/V; cnt=np.bincount(np.concatenate(R),minlength=V); z0=zmap(cnt,pr)
    def r2(gs):
        c2=cnt.copy(); pp=[np.delete(pr,[i for g in gs for i in g])]
        for g in gs: h=np.bincount(np.concatenate([R[i] for i in g]),minlength=V); c2=c2-h+(h>0); pp.append([(h>0).mean()])
        return np.corrcoef(z0,zmap(c2,np.concatenate(pp)))[0,1]**2
    for nm,q in (("all",S),("no_coord",S[~S.coord]),("explicit",S[S.expl])):
        e=[(ix[first[r.study_a]],ix[first[r.study_b]]) for r in q[q.project==t.project].itertuples() if r.study_a in first and r.study_b in first]
        if not e: continue
        gs=[sorted(x) for x in nx.connected_components(nx.Graph(e)) if len(x)>1]; real=r2(gs); sz=[len(g) for g in gs]; nl=[]
        for _ in range(400):
            pk=rng.permutation(len(names))[:sum(sz)]; k=0; h=[]
            for z in sz: h.append(list(pk[k:k+z])); k+=z
            nl.append(r2(h))
        out.append(dict(project=t.project,target=t.target[:22],set=nm,groups=len(gs),r2=real,p=(1+sum(x<=real for x in nl))/401,edges=str(sorted(map(tuple,gs)))))
o=pd.DataFrame(out); o.drop(columns="edges").to_csv(OUT/"refit_a.csv",index=False)
for s,g in o.groupby("set"): k=int((g.p<=.05).sum()); print(s,"targets",len(g),"below 5th pct",k,"reviews",g.project.nunique(),"with any",g[g.p<=.05].project.nunique(),"median r2 %.4f"%g.r2.median())
inc={"social":"all_merged","cue_reactivity":"1_reward_neutral_2020_","problem_solving":"global_calculationandv","executive_function":"all","emotion_regulation_2022":"reappraisal","vbm_of_substance_use":"all_drug_classes","vbm_of_ptsd":"nonptsdgtptsd_merged"}
print(o.drop(columns="edges").pivot(index=["project","target"],columns="set",values="p").round(3).to_string())
