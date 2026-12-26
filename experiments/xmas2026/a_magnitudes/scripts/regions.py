"""Region-name normaliser: printed label -> (structure, hemisphere). Conservative: returns None when unsure."""
import re
SUB=['accumb','amyg','caud','hippo','pal','put','thal']
DK=['bankssts','caudalanteriorcingulate','caudalmiddlefrontal','cuneus','entorhinal','fusiform','inferiorparietal','inferiortemporal','isthmuscingulate','lateraloccipital','lateralorbitofrontal','lingual','medialorbitofrontal','middletemporal','parahippocampal','paracentral','parsopercularis','parsorbitalis','parstriangularis','pericalcarine','postcentral','posteriorcingulate','precentral','precuneus','rostralanteriorcingulate','rostralmiddlefrontal','superiorfrontal','superiorparietal','superiortemporal','supramarginal','frontalpole','temporalpole','transversetemporal','insula']
# used on a squashed label (lower-case, letters only, hemisphere words and gyrus/cortex/lobule/volume/thickness removed)
SYN={
 'accumb':['accumbens','nucleusaccumbens','nacc','accumbensarea','naccaccumbens','nucleusaccumbensarea','nac','nucleiaccumbens','accumb'],
 'amyg':['amygdala','amygdalae','amy','amyg','amygdaloid','amygdalacomplex'],
 'caud':['caudate','caudatenucleus','caudatenuclei','caud','cau','nucleuscaudatus','nucleuscaudate'],
 'hippo':['hippocampus','hippocampal','hippo','hipp','hip','hippocampi','totalhippocampus','wholehippocampus','hippocampalformation','hc'],
 'pal':['pallidum','globuspallidus','pallidal','pall','gp','pal','pallidumglobus'],
 'put':['putamen','put'],
 'thal':['thalamus','thalamusproper','thal','thalamic','wholethalamus','thalami','tha'],
 'bankssts':['bankssts','banksofsts','banksofsuperiortemporalsulcus','bankssuperiortemporalsulcus','bankssupeirortemporalsulcus','bankofsts','bankofthesuperiortemporalsulcus','banksofthesuperiortemporalsulcus','bankofsuperiortemporalsulcus','superiortemporalsulcusbanks','bankssupetemp','bankssuptempsulcus','bank','banks','superiortemporalsulcusbank','banksuperiortemporalsulcus','bankssuperiortemporal','sulcussuperiortemporal','bankssupstsulcus','bankssts','bsts'],
 'caudalanteriorcingulate':['caudalanteriorcingulate','caudalacc','caudalanteriorcing','caudalcingulate','anteriorcingulatecaudal','cacc','caudalanteriorcingulum','caudalanteriorcingulated'],
 'caudalmiddlefrontal':['caudalmiddlefrontal','middlefrontalcaudal','caudalmfg','caudalmiddlefront','cmf','cmfg','caudalmidfrontal'],
 'cuneus':['cuneus'],'entorhinal':['entorhinal'],'fusiform':['fusiform'],
 'inferiorparietal':['inferiorparietal','parietalinferior','inferiorparietallobe','ipl','infparietal'],
 'inferiortemporal':['inferiortemporal','temporalinferior','itg','inftemporal'],
 'isthmuscingulate':['isthmuscingulate','cingulateisthmus','isthmusofcingulate','isthmusofthecingulate','isthmus','isthmusofcingulum','isthmuscingulum','isthmuscingulated'],
 'lateraloccipital':['lateraloccipital','occipitallateral'],
 'lateralorbitofrontal':['lateralorbitofrontal','lateralorbitalfrontal','orbitofrontallateral','lateralofc','lofc','lof','lateralorbitofrontallateral','latorbitofrontal'],
 'lingual':['lingual'],
 'medialorbitofrontal':['medialorbitofrontal','medialorbitalfrontal','orbitofrontalmedial','medialofc','mofc','mof','medorbitofrontal'],
 'middletemporal':['middletemporal','temporalmiddle','mtg','midtemporal','medialtemporalmiddle'],
 'parahippocampal':['parahippocampal','parahippocampus','phg'],
 'paracentral':['paracentral'],
 'parsopercularis':['parsopercularis','opercularis','inferiorfrontalparsopercularis','inferiorfrontalopercularis','ifgparsopercularis','parsopercularisofinferiorfrontal','parsopercularisinferiorfrontal','frontalparsopercularis','ifgopercularis'],
 'parsorbitalis':['parsorbitalis','orbitalis','inferiorfrontalparsorbitalis','inferiorfrontalorbitalis','ifgparsorbitalis','parsorbitalisofinferiorfrontal','parsorbitalisinferiorfrontal','ifgorbitalis'],
 'parstriangularis':['parstriangularis','triangularis','inferiorfrontalparstriangularis','inferiorfrontaltriangularis','ifgparstriangularis','parstriangularisofinferiorfrontal','parstriangularisinferiorfrontal','ifgtriangularis'],
 'pericalcarine':['pericalcarine'],
 'postcentral':['postcentral'],
 'posteriorcingulate':['posteriorcingulate','cingulateposterior','pcc','posteriorcing','posteriorcingulated','posteriorcingulum'],
 'precentral':['precentral'],'precuneus':['precuneus'],
 'rostralanteriorcingulate':['rostralanteriorcingulate','rostralacc','rostralanteriorcing','rostralcingulate','anteriorcingulaterostral','racc','rostralanteriorcingulum','rostralanteriorcingulated'],
 'rostralmiddlefrontal':['rostralmiddlefrontal','middlefrontalrostral','rostralmfg','rostralmiddlefront','rmf','rmfg','rostralmidfrontal'],
 'superiorfrontal':['superiorfrontal','frontalsuperior','sfg','supfrontal'],
 'superiorparietal':['superiorparietal','parietalsuperior','superiorparietallobe','spl','supparietal'],
 'superiortemporal':['superiortemporal','temporalsuperior','stg','suptemporal'],
 'supramarginal':['supramarginal','smg'],
 'frontalpole':['frontalpole','polefrontal','frontalpolar'],'temporalpole':['temporalpole','poletemporal','temporalpolar'],
 'transversetemporal':['transversetemporal','heschl','heschls','temporaltransverse','transversetemporalheschls','heschlsgyrus','transversetemporalheschl'],
 'insula':['insula','insular'],
}
LOOK={}
for k,v in SYN.items():
    LOOK[k]=k
    for s in v: LOOK[s]=k
BAD=re.compile(r'subfield|ca[1-4]\b|subicul|dentate|fimbria|\bhead\b|\btail\b|\bbody\b|nucleus of|basolateral|centromedial|core\b|shell\b|sulc(us|al)? depth|anterior insula|posterior insula|white matter|\bwm\b|asymmetr|ratio|/|\+|ventricle|curvature|gyrification',re.I)
def hemi(s):
    t=s.strip(); l=t.lower().replace('_',' ')
    L=bool(re.search(r'\bleft\b|\blh\b|^l[\s\.\-_]|[\s,\(\-_]l[\)\.]?$|\(l\)|\blt\b|^ctx-lh|^left|\bl\.',l)); R=bool(re.search(r'\bright\b|\brh\b|^r[\s\.\-_]|[\s,\(\-_]r[\)\.]?$|\(r\)|\brt\b|^ctx-rh|^right|\br\.',l))
    if L and not R: return 'L'
    if R and not L: return 'R'
    if re.search(r'bilateral|total|both|mean|l\s*\+\s*r|average|whole',l): return 'B'
    return ''
def squash(s):
    l=s.lower(); l=re.sub(r'\^?[a-z\*#†‡§]$' if re.search(r'\^[a-z\*#†‡§]$',l) else r'[\*#†‡§]+$','',l)
    l=re.sub(r'\([^)]*(mm|cm|ml|vol|thick|ba|brodmann|%|dk|aparc)[^)]*\)','',l)
    l=re.sub(r'\b(ctx|lh|rh|left|right|lt|rt|bilateral|total|both|average|gyrus|gyri|cortex|cortical|lobule|volumes?|vol|thickness|gray|grey|matter|gm|hemisphere|mean|area|region|the|mm3|mm|cm3|ml|whole|proper|sulcus of|l|r)\b\.?','',l.replace('_',' ').replace('-',' ').replace("'",'').replace('’',''))
    return re.sub(r'[^a-z]','',l)
import functools
@functools.lru_cache(None)
def norm(label):
    """returns (structure or None, hemisphere)"""
    if not label or len(label)>90: return None,''
    h=hemi(label)
    if BAD.search(re.sub(r'\b(L|R)\s*/\s*(L|R)\b','',label)): return None,h
    q=squash(label); 
    if q in LOOK: return LOOK[q],h
    if len(q)>=8:
        import difflib
        c=difflib.get_close_matches(q,[x for x in LOOK if len(x)>=7],1,0.9)
        if c and (c[0][:4]==q[:4]): return LOOK[c[0]],h
    # camel/concatenated FreeSurfer names e.g. lhprecuneus, Lhippo, L_bankssts
    m=re.match(r'^(left|right|lh|rh|l|r)(.+)$',re.sub(r'[^a-z]','',label.lower()))
    if m:
        q2=re.sub(r'(thickness|volume|gyrus|cortex)$','',m.group(2))
        if q2 in LOOK: return LOOK[q2],('L' if m.group(1)[0]=='l' else 'R')
    return None,h
def tissue(s): return 'sub' if s in SUB else 'cort'
