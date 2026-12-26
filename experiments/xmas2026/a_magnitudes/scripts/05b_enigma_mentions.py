"""Leak check. (1) every ENIGMA mention inside the batch texts readers see; (2) in the full article texts (readers may grep them),
sentences that mention ENIGMA AND print an effect size; (3) sentences where regions look chosen from ENIGMA."""
import re, json, pathlib, collections
B=pathlib.Path(__file__).resolve().parents[1]
E=re.compile(r'ENIGMA|Enhancing Neuro ?Imaging Genetics|van Erp',re.I)
NUM=re.compile(r"(cohen.?s?.? ?d|\bd\s*[=:]|hedges|effect size)[^.;]{0,40}[-+−]?0?\.\d",re.I)
CH=re.compile(r'(select|chose|choose|focus|a priori|a-priori|region(s)? of interest|ROI|based on|restrict|guided|hypothes)',re.I)
def sents(t): return re.split(r'(?<=[\.\?!])\s+(?=[A-Z\[(])',t)
print('== (1) batch texts (what readers are given)')
for d in('batches','blind'):
    for f in sorted((B/'work'/d).glob('*.txt')):
        cur=''; 
        for line in f.read_text().split('\n'):
            if line.startswith('######## PAPER'): cur=line.split()[2]
            if E.search(line):
                for s in re.split(r'(?<=[\.\?!])\s+(?=[A-Z])| \|\| ',line):
                    if E.search(s): print(f.stem,cur,'NUMBERS' if NUM.search(s) else '-',line[:9].strip(),'|',s[:230])
print('\n== (2) full article texts: ENIGMA sentence with an effect size'); chosen=collections.defaultdict(list); n=0
for f in sorted((B/'work/batches/text').glob('*.txt')):
    S=sents(f.read_text())
    for i,s in enumerate(S):
        if E.search(s):
            n+=1
            if NUM.search(s): print(f.stem,'|',s[:330])
            if CH.search(s): chosen[f.stem].append(s[:330])
print('\nENIGMA sentences in all texts:',n)
print('\n== (3) possible region choice from ENIGMA')
for p,v in chosen.items():
    for s in v: print(p,'|',s)
