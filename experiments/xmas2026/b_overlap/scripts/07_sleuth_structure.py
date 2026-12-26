"""How did the reviews' own Sleuth/GingerALE files group foci? One '// Subjects=' line = one ALE experiment. If contrasts from one
subject group had been pooled (Turkeltaub 2012), a paper would have one block, or several name lines above one Subjects line."""
import re
from collections import Counter
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; RAW = Path("/home/user/neurometabench/raw/meta-datasets")
D = {"1. Social - Pintos Lobo": "social", "2. VBM of PTSD - Pankey": "vbm_of_ptsd", "3. VBM of Substance Use - Hill-Bowen": "vbm_of_substance_use", "5. Cue Reactivity - Hill-Bowen": "cue_reactivity",
     "7. Decision Making - Poudel": "decision_making", "11. Problem Solving - Bartley": "problem_solving", "18. Executive Function - Niendam": "executive_function", "Emotion Regulation - 2022 - Morawetz": "emotion_regulation_2022"}
rows = []
for d, pr in D.items():
    for f in sorted((RAW / d).glob("*.txt")):
        t = f.read_text(errors="replace")
        if not re.search(r"Subjects\s*=", t): continue
        heads, blocks = [], []  # name lines since the last Subjects line
        for ln in re.split(r"[\r\n]+|(?=//\s*Subjects)", t):
            ln = ln.strip()
            if not ln.startswith("//") or re.match(r"//\s*Reference", ln): continue
            if re.match(r"//\s*Subjects", ln): blocks.append(heads); heads = []
            else: heads.append(ln.strip("/ \t"))
        named = [b for b in blocks if b]
        st = [re.split(r"[;:]", b[0])[0].strip().lower() if re.search(r"[;:]", b[0]) else re.sub(r"((19|20)\d\d).*", r"\1", b[0]).lower() for b in named]
        c = Counter(st)
        rows.append(dict(project=pr, file=f.name, experiments=len(blocks), blocks_with_2plus_name_lines=sum(len(b) > 1 for b in blocks), distinct_study_labels=len(c), labels_with_2plus_experiments=sum(v > 1 for v in c.values()), max_experiments_one_label=max(c.values(), default=0)))
o = pd.DataFrame(rows); o.to_csv(ROOT / "tables/sleuth_structure.csv", index=False); print(o.to_string())
