"""Manual triage for Parkinson's (captions + headers only). -> work/select_pd.json"""
import json, pathlib
B=pathlib.Path(__file__).resolve().parents[1]; C=json.load(open(B/'work/cand_pd.json'))
W='''10147801|T4 10493673|#1 10817693|T3 10844415|T2 10916445|T7 10951636|T2 10980751|T3 11017430|#2 11081548|T3 11160119|#1 11222218|#2 11222218|#7 11226409|T2 11407370|T3 11555067|T2 11625911|T3
12061859|T4 12098468|T2 12162818|T2 12283571|T2 12385503|T12 12855947|T3 13121179|#2 13121599|T1 13128858|T2 13194581|T1 13297024|T3 13319433|T3 13347415|T2 13351084|T2 
13499007|#Absolute_subcortical 13506707|#3 3045463|T1 3068920|T1 3661458|T4 3742686|T2 4018208|T2 4379878|T3 4424152|T2 4502575|T1 4502575|T2 4626534|T1 4671477|T2 4720723|T1 4754077|T1 4838560|T2
4939290|T4 5154847|T3 5226806|#2 5389981|#1 5943040|T3 6011356|T2 6062671|#1 6171218|T2 6193198|#3 6726201|T4 6767501|T2 6839310|T3 6839310|T4 6848175|#p6 6964599|T2 7016450|T2 7027785|T2 7166193|T1
7337947|T2 7453060|T4 7851138|T1 7870551|T2 7958639|T3 7958639|#p3 7958639|#p5 8009831|T2 8155279|#5 8189666|T2 8770804|T3 8857118|#6 9019319|T2 9130201|T2 9314988|#7 9314988|#8 9314988|#9 9723125|T1
9840947|T3 6965152|T4 13104804|T5 12032125|#p22'''.split()
S={m['pmcid']:m for m in C}; sel={}
for w in W:
    p,t=w.split('|'); p='PMC'+p; t=t.replace('_',' ') if t.startswith('#') else t
    if p not in S: print('missing',w); continue
    hit=[x['tid'] for x in S[p]['tables'] if x['tid']==t or (t.startswith('#') and (x['tid'].endswith(t) or (len(t)>8 and t in x['tid'])))]
    if not hit: print('nohit',w,[x['tid'][-28:] for x in S[p]['tables']]); continue
    if p=='PMC13499007': hit=[h for h in hit if 's009' in h]   # s002/s008 compare responder subgroups, not PD vs controls; its thickness table uses the Destrieux atlas
    if len(hit)>1: print('multi',w,[h[-60:] for h in hit])
    for h in hit[:1]: sel.setdefault(p,[]).append(h)
json.dump(sel,open(B/'work/select_pd.json','w')); print(len(sel),'papers',sum(map(len,sel.values())),'tables')
