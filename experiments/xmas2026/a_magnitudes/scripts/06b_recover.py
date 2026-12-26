"""Rows a reader had to drop only because of how the table was printed. Re-pointed here (by the analyst, not a blinded reader); still pointers, no typed statistic.
Writes work/batches/<k>_90.json + work/out_primary/<k>_90.json, which 07_effects.py lets replace the reader's entry for the same table."""
import json, re, subprocess, pathlib, glob
B=pathlib.Path(__file__).resolve().parents[1]; T={}; A={}
for f in glob.glob(str(B/'work/batches/*_[0-8][0-9].json')):
    for t in json.load(open(f))['tables']: T[t['id']]=t
for f in glob.glob(str(B/'work/out_primary/*_[0-8][0-9].json')):
    for a in json.load(open(f)): A[a['id']]=a
def put(k,tabs,anns):
    json.dump(dict(batch=f'{k}_90',disorder=k,tables=tabs),open(B/f'work/batches/{k}_90.json','w')); json.dump(anns,open(B/f'work/out_primary/{k}_90.json','w'),ensure_ascii=False,indent=1)
# --- schizophrenia: beta ± SE in one cell
i='PMC8379533|T3'; t2=A['PMC8379533|T2']
a=dict(id=i,usable=True,selection='apriori',selection_evidence=t2['selection_evidence'],method=t2['method'],covariates='age, age^2, sex, ICV',site=t2['site'],note='recovered: beta ± SE share a cell; hippocampus row only (amygdala repeats T2)',
  blocks=[dict(patients='SCZ',controls='CTL',stratum='mixed',n_pat=452,n_ctl=753,measure='volume',disp='SE',rows=[dict(region='hippo',hemi='B',r=1,cells=dict(diff=[1,2],diff_se=[1,2]))])])
put('scz',[T[i]],[a])
# --- Parkinson's
out=[]; tabs=[]
i='PMC4502575|T2'; a=json.loads(json.dumps(A[i])); b=json.loads(json.dumps(a['blocks'][0])); b.pop('fix'); b.update(rows='auto',row_range=[11,12],thousands_point=True); a['blocks'].append(b); a['note']='recovered: putamen printed with a point as thousands separator (4.620 = 4620)'; out.append(a); tabs.append(T[i])
i='PMC5226806|mmc1.docx#2'; a=json.loads(json.dumps(A[i])); reg={4:'thal',5:'caud',6:'put',7:'pal',8:'hippo',9:'amyg',10:'accumb'}
b=a['blocks'][0]; b2=json.loads(json.dumps(b)); b2.update(hemi='R',rows=[dict(region=s,hemi='R',r=r,cells=dict(pat_mean=[r,2,2],pat_sd=[r,2,3],ctl_mean=[r,1,2],ctl_sd=[r,1,3])) for r,s in reg.items()]); b2.pop('columns'); b2.pop('fix',None)
a['blocks'].append(b2); a['note']='recovered: right hemisphere is the second mean ± SD in each cell'; out.append(a); tabs.append(T[i])
# PDF table whose columns had collapsed: re-split the text layer on white space
pdf=B/'work/supp/PMC12032125/41531_2025_975_MOESM1_ESM.pdf'; x=subprocess.run(['pdftotext','-layout','-f','22','-l','24',str(pdf),'-'],capture_output=True,text=True).stdout
g=[['Variable','Subtype1 (n=59)','Subtype2 (n=120)','Healthy controls (n=115)','Adj.p']]
for l in x.split('\n'):
    if 'MD values' in l: break
    c=re.split(r'\s{2,}',l.strip())
    if len(c)==5 and re.match(r'^[LR]_',c[0]): g.append(c)
i='PMC12032125|MOESM1#p22-24-layout'; tabs.append(dict(id=i,pmcid='PMC12032125',tid='MOESM1#p22-24-layout',caption='Supplementary Table 8. Differences in all imaging features between the two subtypes and HC',foot='',grid=g))
B0=dict(controls='HC',stratum='early-stage',n_ctl=115,measure='thickness',disp='SD',rows='auto')
out.append(dict(id=i,usable=True,selection='complete',selection_evidence='all 68 DK regions printed',method='FreeSurfer',covariates='none for means',site="Second Affiliated Hospital of Zhejiang University, Hangzhou",note='recovered from the PDF text layer; subtypes were found by clustering imaging features, together they are the whole patient group',
  blocks=[dict(B0,patients='Subtype1',n_pat=59,columns=dict(pat_mean=1,ctl_mean=3)),dict(B0,patients='Subtype2',n_pat=120,columns=dict(pat_mean=2,ctl_mean=3))]))
put('pd',tabs,out); print('grid rows',len(g)-1)
