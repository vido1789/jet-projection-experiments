"""Fit a four-quarter recipe inside the training partition; score frozen development arms."""
import argparse
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import workspace

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits
from scripts.ps_gain_generation import BASE, OUT, PLAN, CONFIG, WORK, read
from scripts.revision_jet_analysis import FEATURES, metrics, quantities, save_csv
from src.evaluation.improvement_v2 import exact_cloud_duplicates, physical_eligibility
from src.reproducibility import atomic_json, sha256


def arrays(path, keys):
    with np.load(path,allow_pickle=False) as d:
        return {k:d[k] for k in keys}


def reference(cap, split, force_ids=None):
    raw=Path(PLAN['data'][str(cap)])
    if split=='tune':
        path=WORK/f'cap{cap}/coordinates/tune.npz'
    else:
        path=workspace.path(raw)
    names=('x','mask','labels','ids')
    data=arrays(path,names)
    native=arrays(workspace.path(raw.parent)/'train.npz',names)
    fit=arrays(WORK/f'cap{cap}/coordinates/train.npz',('labels','ids'))
    fitted_ids=fit['ids'][fit['labels']>=5]
    if len(set(fitted_ids)&set(data['ids'])):raise ValueError('Reference and fitted physical rows intersect')
    take=np.isin(native['ids'],fitted_ids)
    if take.sum()!=len(fitted_ids):raise ValueError('Band fit ID unmatched')
    fit_f,fit_e=quantities(native['x'][take],native['mask'][take]); fit_l=native['labels'][take]
    if np.max(abs(fit_e-1))>0.025+1e-12:raise ValueError('Training reference is outside band')
    ok=physical_eligibility(data['x'],data['mask'])
    if force_ids is not None:ok &= np.isin(data['ids'],force_ids)
    f,e=quantities(data['x'][ok],data['mask'][ok])
    label=data['labels'][ok];ident=data['ids'][ok]
    band=abs(e-1)<=PLAN['reference_band']
    result=[]
    for cl in range(5):
        train=fit_f[fit_l==cl]
        center,scale=train.mean(0),train.std(0)
        if np.any(scale<=1e-10):raise ValueError('Degenerate fit observable')
        normalized=(train-center)/scale
        radius=np.median(cKDTree(normalized).query(normalized,k=2)[0][:,1])
        directions=np.random.default_rng(np.random.SeedSequence([231159,cl])).normal(size=(64,6))
        directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        result.append(dict(center=center,scale=scale,directions=directions,threshold=float(radius),
            train_rows=len(train),band=f[band&(label==cl)],inclusive=f[label==cl],band_ids=ident[band&(label==cl)]))
    return result


def calculate(method, state, ref, population, allow, equal_time, wanted, records, seed, cl):
    mask,x=state['mask'][wanted],state['x'][wanted]
    physically=physical_eligibility(x,mask)
    feat,energy=quantities(x[physically],mask[physically]) if physically.any() else (np.empty((0,6)),np.empty(0))
    band=np.abs(energy-1)<=PLAN['reference_band']
    feas=np.abs(energy-1)<=2e-8
    target='inclusive' if population=='inclusive' else 'band'
    if population=='matched_clock_band':
        take=(state['ids'][wanted][physically]%100000)<allow
    elif population=='rejection_band':
        take=band
    else:
        take=np.ones(len(feat),bool)
    f=feat[take]
    if target=='band' and len(ref[target])<2:
        raise ValueError('Insufficient real target support')
    stats=metrics(f,ref,target)
    for j,key in enumerate(FEATURES):
        stats['w1_'+key]=float(wasserstein_distance(f[:,j],ref[target][:,j])) if len(f)>=2 else None
    cost=sum(r['seconds'] for r in records)
    attempts=sum(r['attempts'] for r in records)
    return dict(seed=seed,method=method,population=population,jet_class=cl,attempts=len(x),
        finite=int(np.isfinite(x).all((1,2)).sum()),physical=int(physically.sum()),feasible=int(feas.sum()),in_band=int(band.sum()),
        duplicates=exact_cloud_duplicates(x,mask),max_abs_energy_error=float(np.max(abs(energy-1))) if len(energy) else None,
        wall_seconds=cost,seconds_per_attempt=cost/attempts,shared_clock_seconds=equal_time,
        affordable_per_class=allow,nfe_per_attempt=records[0]['nfe'],projections_per_attempt=records[0]['projections'],
        peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in records),
        peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in records),**stats)


def score_folder(stage,cap,seed,refs,full):
    folder=OUT/stage/f'cap{cap}'/f'g{seed}'
    rec=read(folder/'receipt.json')
    groups={m:[r for r in rec['batches'] if r['method']==m] for m in rec['methods']}
    budget=min(sum(r['seconds'] for r in rs) for rs in groups.values())
    reference_pair=None
    output=[]
    for method,rs in groups.items():
        path=folder/(method+'.npz')
        if sha256(path)!=rec['methods'][method]:raise ValueError('Generation archive digest mismatch')
        data=arrays(path,['x','mask','labels','ids','mask_source_ids'])
        pair=(data['mask'],data['labels'],data['ids'],data['mask_source_ids'])
        if reference_pair is None:reference_pair=pair
        else:
            for a,b in zip(reference_pair,pair):np.testing.assert_array_equal(a,b)
        cost=np.cumsum([r['seconds'] for r in rs])
        allow=sum(r['attempts']//5 for r,t in zip(rs,cost) if t<=budget+1e-10)
        for cl in range(5):
            selected=data['labels']==cl
            pops=['band']
            if full:
                pops+=['inclusive','matched_clock_band']
                if method in ('U','U_domain'):pops+=['rejection_band']
            for pop in pops:
                output.append(calculate(method,data,refs[cl],pop,allow,budget,selected,rs,seed,cl))
    return output


def aggregate(rows):
    names=['sw1','mass_w1','coverage','cov_ratio']+['w1_'+key for key in FEATURES]
    sums=['attempts','finite','physical','feasible','in_band','duplicates','n_eval','reference_rows']
    clocks=['wall_seconds','seconds_per_attempt','shared_clock_seconds','affordable_per_class','nfe_per_attempt',
            'projections_per_attempt','peak_allocated_bytes','peak_reserved_bytes']
    result=[]
    for seed,method,pop in sorted({(r['seed'],r['method'],r['population']) for r in rows}):
        group=[r for r in rows if (r['seed'],r['method'],r['population'])==(seed,method,pop)]
        if len(group)!=5:raise ValueError('Expected exactly one cell per class')
        point=dict(seed=seed,method=method,population=pop)
        point.update({k:sum(r[k] for r in group) for k in sums})
        for name in names:
            values=[r[name] for r in group]
            point[name]=float(np.mean(values)) if all(v is not None for v in values) else None
        point.update({name:group[0][name] for name in clocks})
        for n,key in [('feasible','seconds_per_feasible'),('in_band','seconds_per_band_output')]:
            point[key]=point['wall_seconds']/point[n] if point[n] else None
        result.append(point)
    return result


def tune_scores(stages):
    refs=reference(30,'tune')
    rows=[]
    for st in stages:
        for seed in PLAN['seeds']:
            rows.extend(score_folder(st,30,seed,refs,False))
    return rows,aggregate(rows)


def schedule_summary(macro):
    results={}
    for method in sorted({r['method'] for r in macro}):
        entries=[r for r in macro if r['method']==method]
        eligible=all(r['feasible']==r['attempts'] and r['duplicates']==0 and r['sw1'] is not None for r in entries)
        results[method]=dict(macro_sw1=float(np.mean([r['sw1'] for r in entries])),eligible=eligible)
    return results


def adaptive():
    dest=OUT/'adaptive_design.json'
    if dest.exists():raise FileExistsError(dest)
    rows,macro=tune_scores(['pulse'])
    save_csv(OUT/'pulse_by_class.csv',rows)
    save_csv(OUT/'pulse_by_generator.csv',macro)
    scores=schedule_summary(macro)
    families={}
    for fam in PLAN['families']:
        for op in PLAN['operators']:
            prefix=fam+'_'+op
            zero=scores[prefix+'_zero']['macro_sw1']
            g=np.array([1-scores[prefix+'_q'+str(j)]['macro_sw1']/zero for j in range(1,5)])
            signed=g/max(np.abs(g).max(),1e-16)
            normalized=np.clip(signed,0,1)
            families[prefix]=dict(gains_measured=g.tolist(),schedules={k:(v*normalized).tolist()
                for k,v in PLAN['adaptive_scales'].items()})
    atomic_json(dest,dict(families=families,protocol=sha256(CONFIG),pulse_sha256=sha256(OUT/'pulse_by_generator.csv'),
                data='training tune rows only'))


def select():
    dest=OUT/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    rows,macro=tune_scores(['pulse','fixed','adaptive'])
    save_csv(OUT/'tune_by_class.csv',rows);save_csv(OUT/'tune_by_generator.csv',macro)
    scores=schedule_summary(macro)
    fitted=read(OUT/'adaptive_design.json')['families']
    winners={}
    for fam in PLAN['families']:
        for op in PLAN['operators']:
            key=fam+'_'+op
            sched={**PLAN['initial_schedules'],**fitted[key]['schedules']}
            valid=[k for k in sched if scores[key+'_'+k]['eligible']]
            if not valid:raise ValueError('No eligible training-side recipe '+key)
            best_value=min(scores[key+'_'+k]['macro_sw1'] for k in valid)
            inside=[k for k in valid if scores[key+'_'+k]['macro_sw1']<=best_value+1e-12]
            best=min(inside,key=lambda k:(sum(sched[k]),list(sched).index(k)))
            winners[key]={'schedule':best,'gains':sched[best],**scores[key+'_'+best]}
    atomic_json(dest,dict(winners=winners,training_scores=scores,config_sha256=sha256(CONFIG),
              tune_csv_sha256=sha256(OUT/'tune_by_generator.csv'),validation_features_read_for_selection=False))


def write_ref(dest,refs):
    data=[dict(jet_class=cl,center=r['center'].tolist(),scale=r['scale'].tolist(),directions=r['directions'].tolist(),
               radius=r['threshold'],train_band_rows=r['train_rows'],band_reference_rows=len(r['band']),
               inclusive_reference_rows=len(r['inclusive'])) for cl,r in enumerate(refs)]
    atomic_json(dest/'reference.json',dict(classes=data,features=FEATURES))


def gates(macro):
    rows=[];winners=[]
    band={(r['seed'],r['method']):r for r in macro if r['population']=='band'}
    for candidate in [s+'_'+o for s in ('PSA','PSB') for o in PLAN['operators']]:
        differences=[]
        for seed in PLAN['seeds']:
            cur=band[seed,candidate];final=band[seed,'Final_equal']
            for control in PLAN['controls']:
                comp=band[seed,control]
                estimable=comp['sw1'] is not None and comp['sw1']>0
                full=comp['physical']==comp['attempts']
                gain=1-cur['sw1']/comp['sw1'] if estimable else None
                dm=cur['mass_w1']-comp['mass_w1'] if estimable else None
                dc=cur['coverage']-comp['coverage'] if estimable else None
                tm=cur['seconds_per_attempt']/final['seconds_per_attempt']
                passed=bool(estimable and full and gain>=PLAN['relative_gain'] and dm<=PLAN['mass_margin']
                        and dc>=-PLAN['coverage_margin'] and tm<=PLAN['time_ratio_limit']
                        and cur['feasible']==cur['attempts'] and cur['duplicates']==0)
                row=dict(candidate=candidate,seed=seed,control=control,full_control_pool_eligible=full,
                    estimable_on_returned_physical=estimable,relative_gain=gain,mass_difference=dm,coverage_difference=dc,
                    wall_ratio_to_final=tm,physical_feasibility=cur['feasible']/cur['attempts'],duplicates=cur['duplicates'],passed=passed)
                differences.append(row);rows.append(row)
        # Full-set claims require every comparison; additionally preserve the best informative diagnostic.
        comparable=[r['relative_gain'] for r in differences if r['full_control_pool_eligible'] and r['relative_gain'] is not None]
        winners.append(dict(candidate=candidate,all_generation_gates=all(r['passed'] for r in differences),
            minimum_against_evaluable_full_pools=min(comparable) if comparable else None,
            mean_seconds_per_attempt=float(np.mean([band[s,candidate]['seconds_per_attempt'] for s in PLAN['seeds']]))))
    winners.sort(key=lambda r:(-r['minimum_against_evaluable_full_pools'],r['mean_seconds_per_attempt'],r['candidate']))
    return rows,winners


def develop(cap,force_ids=None):
    refs=reference(cap,'development',force_ids)
    folder=OUT/'development'/f'cap{cap}'
    out=folder if force_ids is None else folder/'matched_reference'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for s in PLAN['seeds']:rows.extend(score_folder('development',cap,s,refs,True))
    macro=aggregate(rows)
    save_csv(out/'by_class.csv',rows);save_csv(out/'by_generator.csv',macro)
    gate,candidates=gates(macro)
    save_csv(out/'gates.csv',gate);save_csv(out/'candidates.csv',candidates);write_ref(out,refs)
    atomic_json(out/'analysis.json',dict(scope='development',cap=cap,protocol_sha256=sha256(CONFIG),
        selected_recipes_sha256=sha256(OUT/'selection.json'),sources=[sha256(folder/f'g{s}/receipt.json') for s in PLAN['seeds']],
        eligible=[r['candidate'] for r in candidates if r['all_generation_gates']],best_diagnostic=candidates[0]['candidate'],
        total_attempts=sum(r['attempts'] for r in macro if r['population']=='band'),full_reference=False if force_ids is not None else True,
        frozen_reference_sha256=sha256(workspace.path(PLAN['data'][str(cap)])),test_access=False))




if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['adaptive','select','development'])
    p.add_argument('--cap',type=int,choices=[30],default=30)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=='adaptive':adaptive()
        elif a.stage=='select':select()
        elif a.stage=='development':develop(a.cap)
