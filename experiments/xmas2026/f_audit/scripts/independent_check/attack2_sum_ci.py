import pandas as pd,numpy as np
from scipy.stats import t as tt
pd.set_option('display.width',220); pd.set_option('display.max_columns',30)
rng=np.random.default_rng(0)
def ci(x):
    x=x.dropna(); g=x.groupby(level=0).mean(); n=len(g)
    if n<2: return f'{x.mean():+.4f} ({len(x)} maps, 1 review)'
    h=tt.ppf(.975,n-1)*g.std(ddof=1)/n**.5; b=np.percentile([rng.choice(g.values,n).mean() for _ in range(4000)],[2.5,97.5]); return f'maps {x.mean():+.4f} reviews {g.mean():+.4f} boot[{b[0]:+.4f},{b[1]:+.4f}] t[{g.mean()-h:+.4f},{g.mean()+h:+.4f}] n={len(x)}/{n} maps>0 {(x>0).sum()}'
