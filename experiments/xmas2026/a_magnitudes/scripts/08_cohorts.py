"""Hand-made cohort map from the readers' `site` field, article text and dataset names. Tag = same named dataset or same scan site (any overlap assumed possible).
Rows: pmcid | match on table id or patient label ('' = whole paper) | tags. A paper without a row is its own cohort. -> tables/cohorts_<k>.csv"""
import pandas as pd, pathlib
B=pathlib.Path(__file__).resolve().parents[1]
S='''10119300||Yangzhou
12486847||Yangzhou
11943912||OpenNeuro
12467907||OpenNeuro;FIDMAG
12058731||NanjingBrain
12234461||NanjingBrain
9523744||NanjingBrain
2855857||NanjingBrain
12274616||Huilongguan
12512609||Huilongguan
13444367||Huilongguan
8016899||Huilongguan
9259382||Huilongguan
9619215||Huilongguan
12275942||MPRC
3298625||MPRC
13230089||WashU-NU;MCIC;NewMexico
9261107||WashU-NU
2996474||WashU-NU
3159796||WashU-NU
3372633||WashU-NU
4112520||WashU-NU
4545387||WashU-NU
4781974||WashU-NU
6161965||WashU-NU
8968669||WashU-NU
3689744||MCIC
9420897||MCIC
7973472||NewMexico
2789296||NewMexico
13650134||PAFIP
6942152||PAFIP
2990822||NIMHANS
4008499||NIMHANS
4493802||Xiangya
9135141||Xiangya
4521864||Oslo
7423802||Oslo
8379533||Oslo
4681604||NKI
5193361||NKI
5775279||Osaka
5802568||Osaka
7065166||Osaka
6873658||Jeonju
9158464||Jeonju
11030485||Melbourne
9605948||Melbourne
4404739||Heidelberg-Mannheim
8563526||Heidelberg-Mannheim
10965930||Tokyo-Keio
3119676||Tokyo-Matsuzawa
4059082||FBIRN
4247350||UPENN
1578552||Karolinska
7451425||Utrecht
7759212||Galway-Dublin
3912045||SaoPaulo
8821164||Zhumadian'''
E='Huilongguan Zhumadian Osaka Oslo Karolinska Utrecht PAFIP Galway-Dublin MPRC UPENN FBIRN MCIC FIDMAG WashU-NU Melbourne SaoPaulo NewMexico Heidelberg-Mannheim'.split()  # sites or datasets named in PMC4668237 / PMC6177304 (text or affiliations)
P='''10493673||PPMI
11222218|ESM.docx#7|PPMI
12061859||PPMI
12098468||PPMI
13104804||PPMI
4379878|PPMI|PPMI
6171218||PPMI
6964599||PPMI
8009831||PPMI
8770804||PPMI
8857118||PPMI
9019319||PPMI
9130201||PPMI
10817693||Izmir
11407370||Izmir
10844415||DonGnocchi
6062671||DonGnocchi
10951636||NSichuan
12283571||NSichuan
10980751||Zhejiang2
11625911||Zhejiang2
12032125||Zhejiang2
11081548||Chungbuk
7958639||Chungbuk
3742686||Hershey
4838560||Hershey
8189666||Hershey
3045463||UCSD
4754077||UCSD
3068920||Stavanger
4018208||Stavanger
5389981||UFlorida
7870551||UFlorida
4502575||MGH
7016450||MGH
13128858||Wuxi
13351084||Wuxi
6726201||Lund
9314988||Lund
4626534||Lund'''
AGE={'scz':'''4404739|Young|21|0
4681604||15.7|0
5193361|NVS|13.0|0
8896343||11.3|1''','pd':'''13121179||20.5|0
4379878|UBC|17.8|0'''}   # pmcid | match | gap in years | printed values age-adjusted
CH='11030485 7973472 8968669 8379533 10149877 7423802 10119300 12310862'.split()   # region list justified (wholly or partly) by citing an ENIGMA result; read from work/enigma_citations_scz.txt
for k,x in(('scz',S),('pd',P)):
    r=[dict(zip(('pmcid','match','tags'),l.split('|'))) for l in x.split('\n')]; d=pd.DataFrame(r); d['pmcid']='PMC'+d.pmcid
    if k=='scz': d['enigma_overlap']=[int(any(t in E for t in z.split(';'))) for z in d.tags]; d['regions_from_enigma']=d.pmcid.str[3:].isin(CH).astype(int)
    if k=='scz':
        for p in CH:
            if 'PMC'+p not in set(d.pmcid): d.loc[len(d)]=['PMC'+p,'','',0,1]
    d.to_csv(B/f'tables/cohorts_{k}.csv',index=False); a=pd.DataFrame([l.split('|') for l in AGE[k].split('\n')],columns=['pmcid','match','gap','adjusted']); a['pmcid']='PMC'+a.pmcid; a.to_csv(B/f'tables/age_gaps_{k}.csv',index=False)
    print(k,d.tags.replace('',None).dropna().nunique(),'shared-cohort tags over',d.pmcid.nunique(),'papers')
