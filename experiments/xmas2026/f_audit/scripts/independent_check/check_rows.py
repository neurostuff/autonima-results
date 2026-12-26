# are cached rows really 10 mm spheres around the foci? rebuild for a few analyses by hand
from mylib import *; import nimare, os
from nimare.utils import get_template
mask=get_template('mni152_2mm',mask='brain'); M=mask.get_fdata()>0; inv=np.linalg.inv(mask.affine); vox=np.argwhere(M)
print('mask vox',M.sum())
for p in ('social','vbm_of_ptsd','decision_making'):
    r=Run(p); ss=J(R+f'{p}/{RUNS[p]}/outputs/nimads_studyset.json'); sp_=[]
    for st in ss['studies'][:12]:
        for a in st['analyses'][:2]:
            if a['id'] not in r.mi or not a['points']: continue
            pts=np.array([q['coordinates'] for q in a['points']],float); sps={q.get('space') for q in a['points']}
            ijk=np.trunc((inv@np.c_[pts,np.ones(len(pts))].T).T[:,:3]) 
            hit=np.zeros(len(vox),bool)
            for q in ijk: hit|=(((vox-q)*2)**2).sum(1)<=100
            row=np.zeros(len(vox),bool); 
            if r.mp.shape[1]!=len(vox): print('shape',r.mp.shape); break
            row[r.mp[r.mi[a['id']]].indices]=True
            sp_.append((sps,len(pts),round(2*(hit&row).sum()/(hit.sum()+row.sum()),3)))
    print(p,r.mp.shape,sp_[:14])
