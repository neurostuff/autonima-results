"""Reader self-check. usage: validate_batch.py <batch.json> <output.json>
Checks schema, that every pointer lands on a numeric cell, that group sizes occur in the article, and prints what was read."""
import json, sys, re, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent)); import pointers, regions as R
STRATA={'chronic','FEP','drug-naive-FEP','mixed','adolescent','treatment-resistant','subtype','early-stage','advanced','unclear','not-target'}
def main(bf,of):
    b=json.load(open(bf)); out=json.load(open(of)); T={t['id']:t for t in b['tables']}; bad=0; seen=set()
    txt=pathlib.Path(bf).parent/'text'
    for a in out:
        i=a.get('id'); E=[]; seen.add(i)
        if i not in T: print('UNKNOWN id',i); bad+=1; continue
        if not a.get('usable'):
            if not a.get('reason'): E.append('usable=false needs a reason')
            print(f"{'ERR' if E else 'ok '} {i}: skipped - {a.get('reason')} {E or ''}"); bad+=bool(E); continue
        if a.get('selection') not in('complete','apriori','sigonly'): E.append('selection must be complete|apriori|sigonly')
        for k in('selection_evidence','method','covariates','site'): 
            if not a.get(k): E.append('missing '+k)
        body=(txt/f"{T[i]['pmcid']}.txt").read_text()+' '+json.dumps(T[i]['grid'],ensure_ascii=False)+T[i]['caption']+T[i]['foot']
        for j,bl in enumerate(a.get('blocks',[])):
            if bl.get('stratum') not in STRATA: E.append(f'block {j}: stratum must be one of {sorted(STRATA)}')
            for k in('n_pat','n_ctl'):
                n=bl.get(k)
                if not isinstance(n,int): E.append(f'block {j}: {k} must be an integer')
                elif not re.search(rf'(?<!\d){n}(?!\d)',body): E.append(f'block {j}: {k}={n} not found in table or article text')
            if bl.get('stat_type') and bl.get('stat_sign') not in('pat-ctl','ctl-pat','unsigned'): E.append(f'block {j}: stat_sign')
            if (bl.get('columns') or {}).get('pct') is not None and bl.get('pct_sign') not in('pat-ctl','ctl-pat'): E.append(f'block {j}: pct_sign')
            if (bl.get('columns') or {}).get('d') is not None and bl.get('d_sign') not in('pat-ctl','ctl-pat','unsigned'): E.append(f'block {j}: d_sign')
            if not bl.get('measure') and not all(isinstance(r,dict) and r.get('measure') for r in (bl.get('rows') if isinstance(bl.get('rows'),list) else [{}])): E.append(f'block {j}: measure')
        recs,err=pointers.resolve(T[i],a); E+=err
        if not recs: E.append('usable but no rows resolved')
        cen=[r for r in recs if not pointers.usable(r) and not pointers.weak(r)]
        if cen: print(f"      note: {len(cen)} rows have no exact number ({[list(r['texts'].values())[:2] for r in cen[:3]]}...): logged as censored. Is every pointer right?")
        if recs and len(cen)==len(recs): E.append('no row has an exact number: skip the table (usable=false) or fix the pointers')
        for r in recs:
            if r['region'] not in R.SUB+R.DK: E.append(f"row {r['r']}: region {r['region']} not in vocabulary")
            pass
        print(f"{'ERR' if E else 'ok '} {i}: {len(recs)} rows, {a.get('selection')}"); bad+=len(E)
        w=sum(not pointers.usable(r) and pointers.weak(r) for r in recs)
        if w: print(f'      note: {w} rows have means/% only (fine if the paper prints no SD, SE, statistic or p)')
        for r in recs[:4]+recs[-2:]: print('     ',r['region'],r['hemi'],r['measure'],f"[{r['patients']} n={r['n_pat']}] pat={r.get('pat_mean')}({r.get('pat_sd')}) ctl={r.get('ctl_mean')}({r.get('ctl_sd')}) {r.get('stat_type') or ''}={r.get('stat')} p={r.get('p_ineq','')}{r.get('p')} d={r.get('d')}")
        for e in E[:12]: print('   !!',e)
    miss=set(T)-seen
    for m in miss: print('MISSING',m)
    print('\nPROBLEMS:',bad+len(miss),'(0 = done)')
if __name__=='__main__': main(*sys.argv[1:3])
