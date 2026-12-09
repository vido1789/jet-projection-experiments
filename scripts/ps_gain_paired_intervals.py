"""Exploratory paired row-and-fit uncertainty for PS against hard, final and instantaneous projection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import workspace

from scripts.audit_revision_jet import physical,observables
from scripts.ps_gain_independent import verify_inputs,read_npz,PLAN,STUDY
from src.reproducibility import atomic_json,sha256

METHODS=['PSA_equal','PSB_equal','PD_equal','Final_equal','RELAX_equal',
         'PSA_weighted','PSB_weighted','PD_weighted','Final_weighted','RELAX_weighted']
REPLICATES=499


@njit(nogil=True)
def integrate(orders,widths,signed_counts,denominator):
    out=np.zeros(len(signed_counts))
    for angle in range(len(orders)):
        order=orders[angle]
        gaps=widths[angle]
        for b in range(len(out)):
            cumulative=0
            integral=0.
            for j in range(len(gaps)):
                cumulative+=signed_counts[b,order[j]]
                integral+=abs(cumulative)*gaps[j]
            out[b]+=integral
    return out/(len(orders)*denominator)


def weights(n,rng):
    w=np.empty((REPLICATES+1,n),dtype=np.int32)
    w[0]=1
    w[1:]=rng.multinomial(n,np.full(n,1/n),size=REPLICATES)
    return w


def transport(left,right,left_counts,right_counts):
    values=np.ascontiguousarray(np.vstack((left,right)).T)
    order=np.argsort(values,axis=1,kind='stable')
    gaps=np.diff(np.take_along_axis(values,order,axis=1),axis=1)
    signed=np.concatenate((left_counts*len(right),-right_counts*len(left)),axis=1)
    return integrate(order,gaps,signed,len(left)*len(right))


def run(cap, common_ids=None):
    ref_path,norms,_=verify_inputs(cap)
    obs=read_npz(ref_path,['x','mask','labels','ids'])
    keep=physical(obs['x'],obs['mask'])
    feat,e=observables(obs['x'][keep],obs['mask'][keep]);labels=obs['labels'][keep]
    ids=obs['ids'][keep]
    if common_ids is not None:
        positions=np.argsort(ids)
        aligned=positions[np.searchsorted(ids[positions], common_ids)]
        np.testing.assert_array_equal(ids[aligned], common_ids)
        feat,e,labels=feat[aligned],e[aligned],labels[aligned]
        if np.any(abs(e-1)>.025): raise ValueError('Common reference outside band')
    roots=STUDY/f'generation/development/cap{cap}'
    dest=STUDY/'uncertainty'; dest.mkdir(exist_ok=True)
    # A weight on a reference jet is shared across all generators and methods.
    ref_values=[];ref_counts=[];angles=[]
    for cl in range(5):
        d=np.random.default_rng(np.random.SeedSequence([231159,cl])).normal(size=(64,6))
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        center,scale=norms[cl]
        real=((feat[(labels==cl)&(abs(e-1)<=.025)]-center)/scale)@d.T
        ref_values.append(real);angles.append(d)
        ref_counts.append(weights(len(real),np.random.default_rng([241371,cap if common_ids is None else 0,cl])))
    def per_generator(seed):
        folder=roots/f'g{seed}'
        arr=np.empty((len(METHODS),REPLICATES+1))
        synthetic_counts=[weights(320,np.random.default_rng([241372,seed,cl])) for cl in range(5)]
        for j,name in enumerate(METHODS):
            p=read_npz(folder/(name+'.npz'),['x','mask','ids','labels'])
            if not physical(p['x'],p['mask']).all():raise ValueError('Paired inference requires all attempts')
            f,_=observables(p['x'],p['mask'])
            per_class=[]
            for cl in range(5):
                rows=p['labels']==cl
                if not np.array_equal(p['ids'][rows],100000*cl+np.arange(320)):
                    raise ValueError('Unexpected order of generated attempts')
                center,scale=norms[cl]
                left=((f[rows]-center)/scale)@angles[cl].T
                per_class.append(transport(left,ref_values[cl],synthetic_counts[cl],ref_counts[cl]))
            arr[j]=np.mean(per_class,axis=0)
        return arr
    integrate(np.array([[0,1]]),np.array([[1.]]),np.array([[1,-1]],np.int32),1)
    with ThreadPoolExecutor(max_workers=3) as ex:
        all_draws=np.stack(list(ex.map(per_generator,PLAN['development_seeds'])))
    gen_w=weights(3,np.random.default_rng([241373,cap if common_ids is None else 0])).T/3
    with ((roots if common_ids is None else roots/'matched_reference')/'by_generator.csv').open() as handle:
        primary={(int(r['seed']),r['method']):float(r['sw1']) for r in csv.DictReader(handle) if r['population']=='band' and r['method'] in METHODS}
    diff=max(abs(all_draws[i,j,0]-primary[s,m]) for i,s in enumerate(PLAN['development_seeds']) for j,m in enumerate(METHODS))
    if diff>1e-7:raise ValueError(('W1 discrepancy',diff))
    if common_ids is not None:
        return all_draws,gen_w
    report=[]
    for j,method in enumerate(METHODS):
        if not method.startswith('PS'):continue
        for control in ['PD','Final','RELAX']:
            rival=control+'_'+method.split('_')[1]
            pair=1-all_draws[:,j]/all_draws[:,METHODS.index(rival)]
            sample=(pair*gen_w).sum(0)
            interval=np.quantile(sample[1:],[.025,.975])
            report.append(dict(cap=cap,candidate=method,control=rival,mean_fractional_gain=sample[0],
                percentile_lower=interval[0],percentile_upper=interval[1],minimum_fit=pair[:,0].min(),maximum_fit=pair[:,0].max()))
    csv_path=dest/f'paired_{cap}.csv'
    with csv_path.open('w',newline='') as out:
        writer=csv.DictWriter(out,report[0]);writer.writeheader();writer.writerows(report)
    np.savez_compressed(dest/f'sw1_draws_{cap}.npz',sliced_w1=all_draws,generator_weights=gen_w,methods=METHODS)
    atomic_json(dest/f'paired_{cap}.json',dict(bootstrap_draws=REPLICATES,all_transport_angles=64,reference_rows=list(map(len,ref_values)),
        metric_difference_from_original=diff,table=sha256(csv_path),design='Additional exploratory nominal paired percentile intervals after observing development selection. Native reference rows resampled within class, shared among arms and fits. Reused synthetic attempt IDs resampled within class/fit, shared among arms. Three generator initializations resampled as levels. No collision IDs. Marginal 95% intervals, not confirmatory.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cap',type=int,choices=[30])
    with threadpool_limits(limits=1):run(p.parse_args().cap)
