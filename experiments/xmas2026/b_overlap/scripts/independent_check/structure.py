import json,re,collections
from pathlib import Path
import numpy as np, pandas as pd
N=Path("/home/user/neurometabench/data"); T=pd.read_csv(N/"selected_targets.csv")
print(T.to_string())
for p in sorted(set(T.project)):
    ss=json.loads((N/f"nimads/{p}/merged/nimads_studyset.json").read_text()); an=json.loads((N/f"nimads/{p}/merged/nimads_annotation.json").read_text())
    an=an[0] if isinstance(an,list) else an
    note={n["analysis"]:n["note"] for n in an["notes"]}
    for t in T[T.project==p].target:
        ks=[];npt=[]
        for s in ss["studies"]:
            a=[x for x in s["analyses"] if note.get(x["id"],{}).get(t) is True and x["points"]]
            if a: ks.append(len(a)); npt+=[len(x["points"]) for x in a]
        c=collections.Counter(ks); print(p,t,"papers",len(ks),"analyses",sum(ks),"share multi %.2f"%np.mean(np.array(ks)>1),"max",max(ks),dict(sorted(c.items())),"peaks med",np.median(npt),"mean %.1f"%np.mean(npt))
    s=ss["studies"][0]; print("  ex:",s["id"],s["name"],[ (a["id"],a["name"][:60],len(a["points"])) for a in s["analyses"]][:4])
