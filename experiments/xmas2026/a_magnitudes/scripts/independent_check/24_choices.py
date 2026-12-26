import sys,json; sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_a/copy/scripts'); sys.path.insert(0,'/tmp/claude-0/s/069681506837/scratchpad/verify_a')
exec(open('/tmp/claude-0/s/069681506837/scratchpad/verify_a/20_overlap_runs.py').read().split("if __name__")[0])
import importlib, regions as RG
C=importlib.import_module('09_clean')
A='/home/user/autonima-results/experiments/xmas2026/a_magnitudes/'
f=e0.copy(); f.loc[f.pmcid=='PMC3413315',['tags','enigma_overlap']]=['WashU-NU',1]
m=[m for m in json.load(open(A+'work/cand_scz.json')) if m['pmcid']=='PMC13736653'][0]; g=m['tables'][0]['grid']; add=[]
n1,n2=381,243
for r in g[1:]:
    s,h=RG.norm(r[0]); 
    if not s: print('?',r[0]); continue
    t=float(r[5].replace('−','-')); d=t*np.sqrt(1/n1+1/n2)*(1-3/(4*(n1+n2-2)-1)); add.append(dict(pmcid='PMC13736653',tags='PMC13736653',region=s,hemi=h,tissue='cort',g=d,v=(n1+n2)/(n1*n2)+d*d/2/(n1+n2),n_pat=n1,n_ctl=n2,selection='complete',enigma_overlap=0,regions_from_enigma=0,sign_means=0))
ad=pd.DataFrame(add); print(len(ad),'rows; r with ENIGMA alone', r_(ad.g.values,np.array([E.loc[('cort',a,b)].scz for a,b in zip(ad.region,ad.hemi)])),'bipolar',r_(ad.g.values,np.array([E.loc[('cort',a,b)].bipolar for a,b in zip(ad.region,ad.hemi)])))
run('add PMC13736653 (Vanderbilt, 27% bipolar)',pd.concat([f,ad],ignore_index=True))
run('add PMC13736653, no ENIGMA sites',pd.concat([f[f.enigma_overlap==0],ad],ignore_index=True))
run('drop PMC7502838 (same EfCiP sample as excluded PMC7174331)',f[f.pmcid!='PMC7502838'])
# put back both excluded papers and drop nothing: raw effects without exclusions
ex=json.load(open(B/'scripts/exclusions.json')); json.dump({},open(B/'scripts/exclusions.json','w'))
import subprocess,shutil
subprocess.run([sys.executable,'scripts/07_effects.py','scz'],capture_output=True); subprocess.run([sys.executable,'scripts/09_clean.py','scz'],capture_output=True)
u=pd.read_csv(B/'tables/estimates_scz_nofilter.csv'); uf=pd.read_csv(B/'tables/estimates_scz.csv'); json.dump(ex,open(B/'scripts/exclusions.json','w')); 
for q in ('effects_scz','estimates_scz','estimates_scz_nofilter','effects_scz_filtered','estimates_scz_all','estimates_scz_nofilter_all'): shutil.copy(B/f'tables_orig/{q}.csv',B/f'tables/{q}.csv')
bad=['PMC8379533|T3']
z=u[~u.table.isin(bad)]; run('undo everything: no filter, both excluded papers back, no re-pointed rows, no ENIGMA-chosen lists',z[z.regions_from_enigma==0])
z=z.copy(); z.loc[z.pmcid=='PMC3413315',['tags','enigma_overlap']]=['WashU-NU',1]; run('same and no ENIGMA sites',z[(z.regions_from_enigma==0)&(z.enigma_overlap==0)])
