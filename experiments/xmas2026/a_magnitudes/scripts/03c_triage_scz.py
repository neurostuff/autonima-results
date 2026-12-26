"""Second manual triage round (captions + headers only), after author manuscripts and supplements were added. Final list -> work/select_scz.json"""
import json, pathlib
B=pathlib.Path(__file__).resolve().parents[1]
C=json.load(open(B/'work/cand_scz.json')); T=json.load(open(B/'scripts/triage_scz.json'))
KEEP2='''PMC10754184|#3 PMC12512609|#2 PMC12603685|#5 PMC13701064|materials.docx#2 PMC2709178|T1 PMC2789296|T2 PMC2855857|T2 PMC2996474|T3 PMC3119676|#Table2 PMC3119676|#Table3
PMC3159796|T3 PMC3182327|#1 PMC3298625|T2 PMC3372633|T1 PMC3413315|T2 PMC3589584|T3a PMC3589584|T3b PMC4059082|T2 PMC4059082|T4 PMC4105131|T3 PMC4112520|T2 PMC4308444|T1 PMC4382088|T1
PMC4493802|#1 PMC4493802|#2 PMC4545387|T2 PMC4904038|T2 PMC4960447|#4 PMC6027955|T1 PMC6942152|#6 PMC7030975|T1 PMC7451425|#2 PMC7556324|T3 PMC8016899|#4 PMC8016899|#7 PMC8105323|#2
PMC8293570|MOESM5_ESM.xlsx#Sheet1 PMC8821164|#1 PMC9135141|Table_1.docx#1 PMC9276804|#3 PMC9421451|mmc1.docx#1 PMC9605948|MOESM1_ESM.docx#1 PMC3912045|s004.docx#1 PMC3912045|s005.docx#1 PMC4247350|T4
PMC4681604|T2 PMC4075042|T4 PMC3397169|T1 PMC12234461|#2 PMC5392041|T2 PMC7502838|#1 PMC7217843|#1 PMC13650134|#diagnosis ~ GM Volumes'''.split(' PMC')
KEEP2=[('PMC'+x if not x.startswith('PMC') else x).strip() for y in KEEP2 for x in y.split('\nPMC')]
want=T['include']+KEEP2; drop={'PMC9135141|T2'}; excl=set(T['exclude'])
S={m['pmcid']:m for m in C}; sel={}
for w in want:
    if w in drop: continue
    p,t=w.split('|',1)
    if p in excl or p not in S: print('missing paper',w); continue
    hit=[x['tid'] for x in S[p]['tables'] if x['tid']==t or (t.startswith('#') and x['tid'].endswith(t)) or ('#' in t and x['tid'].endswith(t))]
    if len(hit)<1: print('no hit',w,[x['tid'][-30:] for x in S[p]['tables']][:12]); continue
    if len(hit)>1: print('multi',w,hit)
    for h in hit[:2]:
        if h not in sel.setdefault(p,[]): sel[p].append(h)
json.dump(sel,open(B/'work/select_scz.json','w')); print(len(sel),'papers',sum(map(len,sel.values())),'tables')
