"""Why is the all-independent control above 5% for the biggest target? Foci uniform in the mask vs uniform in the mask grown by 10 mm (equal coverage everywhere)."""
from core import *; import pickle; from scipy.ndimage import distance_transform_edt
S=pickle.load(open(OUT/"foci.pkl","rb")); pad=np.pad(M,6); D=np.argwhere(distance_transform_edt(~pad)*2<=10)-6; rng=np.random.default_rng(5)
for k,n in ((("social","all_merged"),500),(("cue_reactivity","1_reward_neutral_2020_wbonly"),500)):
    P=S[k]; con=[len(c) for p in P for c in p]; pap=[sum(len(c) for c in p) for p in P]
    for nm,sz in (("contrasts",con),("papers",pap)):
        for w,pool in (("in mask",VOX),("grown mask",D)):
            h=[fit([row(pool[rng.integers(len(pool),size=z)]) for z in sz])["nsig"]>0 for _ in range(n)]; print(k,nm,len(sz),w,"FWER %.3f"%np.mean(h),"se %.3f"%(np.std(h)/np.sqrt(n)),flush=True)
