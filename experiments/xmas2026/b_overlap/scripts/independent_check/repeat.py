"""Exact repeats across contrasts of one paper, and their share of the similarity."""
from core import *; import pickle, itertools
S=pickle.load(open(OUT/"foci.pkl","rb"))
def near(x,y,r): return (np.sqrt(((x[:,None]-y[None])**2).sum(-1)).min(1)*2<=r).mean()
for k in [("social","all_merged"),("cue_reactivity","1_reward_neutral_2020_wbonly"),("problem_solving","global_calculationandvisuospatialandword_mni_final"),("problem_solving","calculation_mni_final"),("executive_function","all"),("emotion_regulation_2022","reappraisal"),("decision_making","rdm_july2019")]:
    P=S[k]; h=[];e=[];ho=[];bigdup=0;np_=0
    for p in P:
        a=[];b=[];c=[]
        for i,j in itertools.permutations(range(len(p)),2):
            x,y=p[i],p[j]; ex=np.sqrt(((x[:,None]-y[None])**2).sum(-1)).min(1)<=0; a.append(near(x,y,10)); b.append(ex.mean()); np_+=1; bigdup+=ex.mean()>=.8
            if (~ex).any(): c.append(near(x[~ex],y,10))
        if a: h.append(np.mean(a)); e.append(np.mean(b)); 
        if c: ho.append(np.mean(c))
    print(k[0][:10],k[1][:14],"papers",len(h),"hit10 %.3f"%np.mean(h),"exact same voxel %.3f"%np.mean(e),"hit10 among non-identical foci %.3f"%np.mean(ho),"ordered pairs with >=80%% identical: %d of %d"%(bigdup,np_))
