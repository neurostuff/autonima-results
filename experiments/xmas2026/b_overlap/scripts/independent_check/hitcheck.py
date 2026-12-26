"""Do my calibrated models also reproduce the focus-level hit rate (share of foci with a neighbour within 10 mm / 4 mm in another contrast of the paper)?"""
from sim import *
rng=np.random.default_rng(9)
def hits(F):
    a=[];b=[]
    for p in F:
        for i,j in itertools.combinations(range(len(p)),2):
            d=np.sqrt(((p[i][:,None]-p[j][None])**2).sum(-1)).min(1)*2; a.append((d<=10).mean()); b.append((d<=4).mean())
    return np.mean(a),np.mean(b)
for pr,tg in (("problem_solving","calculation_mni_final"),("executive_function","working_memory"),("social","affiliation_merged"),("emotion_regulation_2022","reappraisal"),("decision_making","perceptual_dm_july2019")):
    P=S[(pr,tg)]; sizes=[[len(c) for c in p] for p in P]; off=offsets(P); C=clusters_of(P); r=pd.read_csv(OUT/f"sim_{pr}__{tg}.csv"); ce,cf=r.c_excess[0],r.c_full[0]; print(pr[:10],tg[:14],"data %.3f %.3f"%hits(P),"jitter mm median %.1f"%(np.median(np.sqrt((off**2).sum(1)))*2),end=" ")
    for nm,fn in (("excess",lambda:draw_copy(sizes,ce,off,rng)),("full",lambda:draw_copy(sizes,cf,off,rng)),("cluster",lambda:draw_cluster(C,True,rng)),("indep",lambda:draw_copy(sizes,0,off,rng))): print(nm,"%.3f %.3f"%tuple(np.mean([hits(fn()) for _ in range(8)],0)),end=" | ")
    print()
