"""Region masks from Harvard-Oxford (cortical/subcortical, thr25) and AAL, plus literature spheres for functional areas.
None of these definitions uses Neurosynth. Sub-divisions use fixed MNI cut planes, given below in full."""
import numpy as np, nibabel as nib
from pathlib import Path
A = Path(__file__).resolve().parents[1]/'work'/'atlas'      # filled by 00_get_atlases.sh
if not (A/'HOcort.nii.gz').exists(): raise SystemExit('Atlases missing: run scripts/00_get_atlases.sh once')
_ho = nib.load(A/'HOcort.nii.gz'); AFF = _ho.affine
HO = np.asarray(_ho.dataobj).astype(int); SUB = np.asarray(nib.load(A/'HOsub.nii.gz').dataobj).astype(int); AAL = np.asarray(nib.load(A/'AAL.nii.gz').dataobj).astype(int)
IJK = np.argwhere(np.ones(HO.shape, bool)); XYZ = nib.affines.apply_affine(AFF, IJK).reshape(HO.shape+(3,))
X, Y, Z = XYZ[..., 0], XYZ[..., 1], XYZ[..., 2]; AX = np.abs(X)
def ho(*l): return np.isin(HO, l)
def sub(*l): return np.isin(SUB, l)
def aal(*l): return np.isin(AAL, l)
CEREB = (AAL >= 91) & (AAL <= 116)   # standard AAL-116 image indices (the label csv shipped beside the image is misordered; indices checked by centroid)
GM = (HO > 0) | sub(4,5,6,7,9,10,11,15,16,17,18,19,20,21) | CEREB
def sph(cs, r):
    m = np.zeros(HO.shape, bool)
    for c in cs:
        for s in ((1, -1) if c[0] else (1,)):
            m |= ((X-s*c[0])**2+(Y-c[1])**2+(Z-c[2])**2) <= r*r
    return m
SMAl = ho(26) | aal(19,20); ACCl = ho(29); PARA = ho(28); IPLl = ho(19,20,21); STGl = ho(9,10); MTGl = ho(11,12,13)
SMED = aal(23,24); CAUD = sub(5,16); PUT = sub(6,17); ACB = sub(11,21); BST = sub(8)
from scipy.ndimage import binary_dilation as dil
STSm = (dil(STGl, iterations=2) & MTGl) | (dil(MTGl, iterations=2) & STGl)
M = {
 'anterior_insula': ho(2)&(Y>=5), 'posterior_insula': ho(2)&(Y<5), 'insula': ho(2),
 'dACC': (ACCl|PARA)&(Y>=0)&(Y<=36)&(Z>=20), 'rACC': (ACCl|PARA)&(Y>=30)&(Z>=-6)&(Z<20), 'sgACC': ho(27)|(ACCl&(Z<-4)),
 'ACC': ACCl|(PARA&(Z<40)&(Y<48)), 'PCC': ho(30), 'retrosplenial': (ho(30)|ho(31)|ho(36))&(AX<=16)&(Y<=-42)&(Y>=-62)&(Z>=2)&(Z<=20), 'precuneus': ho(31),
 'vmPFC': (ho(25)|ho(27)|((PARA|ACCl|ho(1))&(AX<=14)))&(Y>=24)&(Z<=0), 'dmPFC': (SMED|PARA)&(AX<=16)&(Y>=20)&(Z>=24),
 'mPFC': (SMED|aal(25,26)|PARA|ho(25))&(AX<=16)&(Y>=30), 'OFC': ho(33)|aal(5,6,9,10,15,16,25,26,27,28), 'mOFC': (ho(33)|ho(25)|aal(5,6,25,26,27,28))&(AX<22)&(Z<0),
 'lOFC': (ho(33)|aal(9,10,15,16))&(AX>=22)&(Z<2), 'dlPFC': (ho(4)|(ho(1)&(Z>=16)&(AX>=22)))&(Y>=10), 'vlPFC': ho(5,6)|aal(15,16), 'IFG': ho(5,6), 'IFG_opercularis': ho(6),
 'IFG_triangularis': ho(5), 'IFJ': sph([(44,8,32)],8), 'frontal_operculum': ho(41), 'aPFC': ho(1)&(Y>=50), 'lateral_PFC': (ho(4)&(Y>=10))|ho(5,6), 'PFC': ho(1,3,4,5,6)&(Y>=10), 'SFG': ho(3),
 'preSMA': (SMAl|SMED|PARA)&(AX<=14)&(Y>0)&(Y<=22)&(Z>=44), 'SMA': SMAl&(Y<=2), 'premotor': ho(3,4,7)&(AX>=16)&(Y>=-10)&(Y<=10)&(Z>=20), 'dPMC': ho(3,4,7)&(AX>=16)&(Y>=-12)&(Y<=8)&(Z>=48),
 'vPMC': ho(7,6)&(AX>=36)&(Y>=-4)&(Y<=12)&(Z>=10)&(Z<48), 'FEF': sph([(30,-4,52)],10), 'M1': ho(7)&(Y<=-4), 'S1': ho(17), 'S2': ho(43), 'rolandic_operculum': ho(42), 'SPL': ho(18), 'IPL': IPLl,
 'IPS': aal(61,62)&(Z>=36), 'SMG': ho(19,20), 'AG': ho(21), 'PPC': ho(18,19,20,21), 'TPJ': (ho(20,21,10,13)|ho(22))&(AX>=42)&(Y<=-40)&(Y>=-64)&(Z>=8)&(Z<=36),
 'STG': STGl, 'STS': STSm, 'pSTS': (ho(10,12,13,20,21))&(AX>=42)&(Y<=-34)&(Y>=-62)&(Z>=-2)&(Z<=20), 'MTG': MTGl, 'ITG': ho(14,15,16), 'temporal_pole': ho(8), 'lateral_temporal': ho(8,9,10,11,12,13,14,15,16),
 'fusiform': ho(37,38,39,40), 'FFA': sph([(40,-52,-18)],10)&GM, 'VWFA': sph([(44,-56,-14)],10)&GM, 'PPA': sph([(26,-44,-10)],10)&GM, 'PHG': ho(34,35),
 'hippocampus': sub(9,19), 'anterior_hippocampus': sub(9,19)&(Y>=-21), 'posterior_hippocampus': sub(9,19)&(Y<-21), 'MTL': sub(9,19)|ho(34,35), 'amygdala': sub(10,20),
 'V1': ho(24,47,48)&(AX<=22), 'extrastriate': ho(22,23,32,36,40)&(Y<=-66), 'LOC': ho(23)|(ho(22)&(Y<=-72)&(Z<=30)), 'MT': sph([(46,-68,4)],10)&GM, 'EBA': sph([(48,-70,2)],10)&GM, 'lingual': ho(36), 'cuneus': ho(32),
 'A1': ho(45), 'auditory_cortex': ho(44,45,46)|(ho(10)), 'caudate': CAUD, 'putamen': PUT, 'ventral_striatum': ACB|((CAUD|PUT)&(Z<=0)&(Y>=4)), 'dorsal_striatum': (CAUD|PUT)&(Z>2), 'striatum': CAUD|PUT|ACB,
 'pallidum': sub(7,18), 'basal_ganglia': CAUD|PUT|ACB|sub(7,18), 'thalamus': sub(4,15), 'hypothalamus': sph([(5,-4,-10)],5), 'VTA_SN': BST&(AX<=14)&(Y>=-26)&(Y<=-12)&(Z>=-20)&(Z<=-6), 'midbrain': BST&(Z>=-20),
 'PAG': sph([(0,-30,-8)],6), 'brainstem': BST, 'cerebellum': CEREB, 'cerebellum_crus': (AAL >= 91)&(AAL <= 94)}
GRID = np.zeros(HO.shape, bool); GRID[::2, ::2, ::2] = True      # 4 mm sub-grid
GMPTS = XYZ[GM & GRID].astype(float)
def points(region, hemi='U'):
    m = M.get(region)
    if m is None: return None
    if hemi == 'L': m = m & (X <= 0)
    if hemi == 'R': m = m & (X >= 0)
    g = m & GRID
    return XYZ[g if g.sum() >= 5 else m].astype(float)
if __name__ == '__main__':
    import csv
    ids = [r['region'] for r in csv.DictReader(open(Path(__file__).resolve().parent/'regions.tsv'), delimiter='\t')]
    print('missing', [i for i in ids if i not in M and i != 'OTHER'], 'extra', [k for k in M if k not in ids])
    for k in ids:
        if k in M: p = XYZ[M[k]]; r = p[p[:, 0] >= 0]; print(f'{k:22s} n={len(p):6d} pts={len(points(k)):5d} R-centroid {r.mean(0).round().astype(int).tolist()} y[{int(p[:,1].min())},{int(p[:,1].max())}] z[{int(p[:,2].min())},{int(p[:,2].max())}]')
