"""Compare frozen development arms at the same measured wall budget in the optimized replay."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import workspace

import numpy as np
from threadpoolctl import threadpool_limits
from scripts.ps_gain_generation_analysis import reference
from scripts.revision_jet_analysis import quantities,metrics,save_csv
from src.evaluation.improvement_v2 import physical_eligibility
from src.reproducibility import sha256,atomic_json

DATA=workspace.path('results/ps_gain_20261123/generation')
DEST=DATA/'lazy'
ACTIVE={'PSA_equal':True,'PSB_equal':True,'RELAX_equal':True,'Final_equal':False,'PD_equal':False}


def evaluate(archive,per_class,refs):
    kept=archive['ids']%100000<per_class
    x,m,labels=archive['x'][kept],archive['mask'][kept],archive['labels'][kept]
    np.testing.assert_array_equal(np.bincount(labels,minlength=5),np.full(5,per_class))
    if not physical_eligibility(x,m).all():raise ValueError('One of the retained attempts is not physical')
    feats,en=quantities(x,m)
    if np.max(abs(en-1))>2e-8:raise ValueError('Feasibility mismatch in endpoint equality check')
    per=[metrics(feats[labels==c],r,'band') for c,r in enumerate(refs)]
    return {'sw1':float(np.mean([r['sw1'] for r in per])), 'mass_w1':float(np.mean([r['mass_w1'] for r in per])),
            'coverage':float(np.mean([r['coverage'] for r in per]))}


def main():
    complete=json.loads((DEST/'profile_complete.json').read_text())
    if complete['status']!='verified':raise ValueError('Endpoint equivalence is required')
    plan=json.loads((DEST/'protocol.json').read_text())
    refs=reference(30,'development')
    records=[];deltas=[]
    for seed in plan['seeds']:
        with (DEST/f'batches_g{seed}.csv').open() as stream:timing=list(csv.DictReader(stream))
        bank={}
        common=None
        for method in ACTIVE:
            path=DATA/f'development/cap30/g{seed}'/(method+'.npz')
            double=json.loads((path.parent/'receipt.json').read_text())
            if sha256(path)!=double['methods'][method]:raise ValueError(path)
            with np.load(path,allow_pickle=False) as f:bank[method]={k:f[k] for k in ('x','mask','ids','labels','mask_source_ids')}
            ids=bank[method]['ids']
            if common is None:common=(ids,bank[method]['mask'],bank[method]['mask_source_ids'])
            for left,right in zip(common,(ids,bank[method]['mask'],bank[method]['mask_source_ids'])):np.testing.assert_array_equal(left,right)
        for rep in range(plan['repetitions']):
            schedules={}
            for method,lazy in ACTIVE.items():
                lines=sorted([r for r in timing if r['method']==method and r['lazy']==str(lazy)
                         and int(r['replicate'])==rep],key=lambda r:int(r['batch']))
                if len(lines)!=4 or any(int(r['attempts'])!=80 for r in lines):raise ValueError('Expected 4 complete balanced batches of 80')
                schedules[method]=np.cumsum([float(r['seconds']) for r in lines])
            budget=min(s[-1] for s in schedules.values())
            affordable={m:int(np.count_nonzero(s<=budget+1e-12)) for m,s in schedules.items()}
            shared=min(affordable.values())
            for kind in ('equal_seconds','identical_prefix'):
                estimate={}
                for method,trace in schedules.items():
                    batches=affordable[method] if kind=='equal_seconds' else shared
                    if not batches:raise ValueError('No class-balanced affordable batch')
                    n=batches*(plan['batch']//5)
                    point=evaluate(bank[method],n,refs)
                    estimate[method]=point
                    records.append(dict(seed=seed,replicate=rep,mode=kind,method=method,budget_seconds=budget,
                       affordable_batches=batches,per_class=n,evaluated_outputs=n*5,elapsed_seconds=trace[batches-1],
                       seconds_left=budget-trace[batches-1],**point))
                for m in ('PSA_equal','PSB_equal'):
                    for ctrl in ('PD_equal','Final_equal','RELAX_equal'):
                        a,b=estimate[m],estimate[ctrl]
                        deltas.append(dict(seed=seed,replicate=rep,mode=kind,candidate=m,control=ctrl,
                                sw1_gain_percent=100*(1-a['sw1']/b['sw1']),mass_w1_difference=a['mass_w1']-b['mass_w1'],
                                coverage_difference=a['coverage']-b['coverage']))
    save_csv(DEST/'equal_time.csv',records);save_csv(DEST/'equal_time_contrasts.csv',deltas)
    atomic_json(DEST/'equal_time_audit.json',dict(population='JetNet30 previously inspected development finite band; first 64 attempts per class measured by the new profile, 320 total per arm per fit. Six measurements per comparison are 3 generators x 2 timing repetitions of the SAME samples.',
         planning='Descriptive follow-up requested after the profile and primary analysis; no use in historical selection or test access.',
         budgets='Minimum total of the five measured curves within each generator and timing repetition. Keep chronological whole class-balanced batches. equal_seconds allows each method as many batches as its elapsed time permits. identical_prefix restricts all arms to the same paired original IDs affordable by the slowest method at that budget.',
         caveat='Batch quantization and empirical sliced W1 depend on the number of outputs. identical_prefix controls the denominator. Small generated populations increase Monte Carlo noise; the two repetitions share outputs. No confirmatory interpretation.',
         clock_sha256=complete['results'],metrics=sha256(DEST/'equal_time.csv'),contrasts=sha256(DEST/'equal_time_contrasts.csv'),
         feature_reference_sha256=sha256(DATA/'development/cap30/reference.json')))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with threadpool_limits(limits=1):main()
