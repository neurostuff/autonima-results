"""ENIGMA Toolbox summary statistics -> tables/enigma_profiles.csv (one case-control profile per disorder)."""
import pandas as pd, pathlib, re
B=pathlib.Path(__file__).resolve().parents[1]; D=B/'work/enigma/enigmatoolbox/datasets/summary_statistics'
F={'scz':('scz_case-controls_CortThick.csv','scz_case-controls_SubVol.csv'),'22q11':('22q_case-controls_CortThick.csv','22q_case-controls_SubVol.csv'),
 'adhd':('adhdallages_case-controls_CortThick.csv','adhdallages_case-controls_SubVol.csv'),'epilepsy_all':('allepi_case-controls_CortThick.csv','allepi_case-controls_SubVol.csv'),
 'epilepsy_gge':('gge_case-controls_CortThick.csv','gge_case-controls_SubVol.csv'),'epilepsy_tleL':('tlemtsl_case-controls_CortThick.csv','tlemtsl_case-controls_SubVol.csv'),'epilepsy_tleR':('tlemtsr_case-controls_CortThick.csv','tlemtsr_case-controls_SubVol.csv'),
 'anorexia':('anorexia_case-controls_CortThick.csv','anorexia_case-controls_SubVol.csv'),'antisocial':('Antisocial_case-controls_CortThick.csv','Antisocial_case-controls_SubVol.csv'),
 'asd':('asd_meta-analysis_case-controls_CortThick.csv','asd_meta-analysis_case-controls_SubVol.csv'),'bipolar':('bd_case-controls_CortThick_adult.csv','bd_case-controls_SubVol_typeI.csv'),
 'mdd':('mddadult_case-controls_CortThick.csv','mdd_case-controls_SubVol.csv'),'ocd':('ocdadults_case-controls_CortThick.csv','ocdadult_case-controls_SubVol.csv'),
 'parkinsons':('parkinsons_case-controls_CortThick_PDvsCN.csv','parkinsons_case-controls_Subvol_PDvsCN.csv')}
S=dict(accumb='accumb',amyg='amyg',caud='caud',hippo='hippo',pal='pal',put='put',thal='thal')
rows=[]
for k,(c,s) in F.items():
    for f,kind in((c,'cort'),(s,'sub')):
        d=pd.read_csv(D/f,encoding='latin1'); d.columns=[x.strip() for x in d.columns]
        dc=[x for x in d.columns if x.startswith('d_')][0]; sc=[x for x in d.columns if x.startswith('se_')]
        for _,r in d.iterrows():
            n=str(r['Structure']).strip()
            if kind=='cort':
                m=re.match(r'^(L|R)_(.+)$',n); 
                if not m: continue
                h,reg=m.group(1),m.group(2).lower()
            else:
                m=re.match(r'^(L|R)(accumb|amyg|caud|hippo|pal|put|thal)$',n)
                if not m: continue
                h,reg=m.groups()
            v=pd.to_numeric(r[dc],errors='coerce'); se=pd.to_numeric(r[sc[0]],errors='coerce') if sc else None
            rows.append(dict(disorder=k,region=reg,hemi=h,tissue=kind,d=v,se=se,file=f))
o=pd.DataFrame(rows); o.to_csv(B/'tables/enigma_profiles.csv',index=False)
print(o.groupby(['disorder','tissue']).d.agg(['count','mean','std','min','max']).round(3))
