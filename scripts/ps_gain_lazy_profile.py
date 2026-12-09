"""Check endpoint bytes and the matched hardware cost of skipping dead projections."""
from pathlib import Path
import os
import sys
import json
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import workspace

import numpy as np
import torch
from scripts.ps_gain_generation import OUT,WORK,BASE,read,mask_banks,paired_noise,arms
from scripts.improvement_v2_train import configure_backend
from scripts.revision_jet_train import gpu_receipt
from scripts.revision_jet_analysis import save_csv
from src.constraints.energy_simplex_chart import decode_energy_amount
from src.constraints.weighted_energy_simplex import TorchWeightedSimplex
from src.data.transforms import MaskedStandardizer
from src.evaluation.improvement_v2 import physical_eligibility
from src.models.diffusion import PointDenoiser,CosineDDPM
from src.reproducibility import sha256,atomic_json
from src.samplers.quarter_gain import sample_quarters
from src.samplers.lazy_quarter_gain import sample_lazy_quarters

DEST=OUT/'lazy'
def profile_config():
    return read(workspace.config("deferred_profile.json"))


def profile(seed,banks):
    hw=gpu_receipt()
    data=WORK/'cap30';g=data/f'g{seed}'
    cfg=read(g/'settings.json')
    configure_backend(cfg)
    norm=MaskedStandardizer.from_dict(read(data/'coordinates/normalizer.json'))
    weights=g/'fit/checkpoints/best.pt'
    if sha256(weights)!=read(g/'fit/summary.json')['checkpoint_sha256']:raise ValueError(weights)
    model=PointDenoiser(**cfg['model']).eval().cuda()
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=False)['model'])
    diffusion=CosineDDPM(100,device='cuda')
    methods={name:recipe for name,recipe in arms('development').items() if name not in ('U','U_domain')}
    variants=[(name,lazy) for name,(fam,op,coeffs) in methods.items()
              for lazy in ([False,True] if fam in ('PSA','PSB','RELAX') else [False])]
    sources={}
    original=OUT/'development/cap30'/f'g{seed}'
    rec=read(original/'receipt.json')
    for name in methods:
        p=original/(name+'.npz')
        if sha256(p)!=rec['methods'][name]:raise ValueError(p)
        with np.load(p) as f:
            ids=f['ids']
            ii=np.argsort(ids%100000*5+ids//100000)[:profile_config()['per_class']*5]
            sources[name]=[f[k][ii] for k in ['x','mask','labels','ids','mask_source_ids']]
    label=np.tile(np.arange(5),profile_config()['per_class'])
    indexes=np.repeat(np.arange(profile_config()['per_class']),5)
    table=read(BASE/f'calibration/cap30/g{seed}/variance.json')['variance']
    batchlog=[]
    for b,start in enumerate(range(0,len(label),profile_config()['batch'])):
        sl=slice(start,start+profile_config()['batch'])
        mask,x,noise,parents=paired_noise(30,seed,'development',label[sl],indexes[sl],banks)
        m,x,noise=(torch.as_tensor(a,device='cuda') for a in (mask,x,noise))
        lab=torch.as_tensor(label[sl],device='cuda')
        cond=lab+5
        op={'equal':TorchWeightedSimplex(norm,m),'weighted':TorchWeightedSimplex(norm,m,lab,table)}
        if b==0:
            with torch.no_grad():
                for _ in range(4):model(x.float(),torch.ones(len(m),device='cuda'),m,cond)
                for operator in op.values():operator(x,99)
            torch.cuda.synchronize()
        for rep in range(profile_config()['repetitions']):
            rng=np.random.default_rng(np.random.SeedSequence([profile_config()['order_seed'],seed,b,rep]))
            for order in rng.permutation(len(variants)):
                name,lazy=variants[order]
                fam,operator,coeff=methods[name]
                run=sample_lazy_quarters if lazy else sample_quarters
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                before=perf_counter()
                state,calls=run(model,diffusion,x,noise,m,cond,op[operator],fam,coeff)
                phys=decode_energy_amount(norm.inverse(state.cpu().numpy(),mask),mask)
                torch.cuda.synchronize()
                elapsed=perf_counter()-before
                peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
                del state
                old,old_m,old_label,old_id,old_parent=(arr[sl] for arr in sources[name])
                if not all(np.array_equal(a,z) for a,z in [(mask,old_m),(label[sl],old_label),
                    (label[sl]*100000+indexes[sl],old_id),(parents,old_parent)]):
                    raise ValueError('Original attempt order or identity differs')
                same=np.array_equal(phys.view('u8'),old.view('u8'))
                useful=physical_eligibility(phys,mask)&(abs((phys[...,2]*np.cosh(phys[...,0])).sum(1)-1)<=2e-8)
                entry=dict(seed=seed,batch=b,method=name,lazy=lazy,replicate=rep,attempts=len(mask),
                        all_bytes_identical=same,coordinates_compared=phys.size,original_output_sha256=rec['methods'][name],
                        max_abs_diff=float(abs(phys-old).max()),useful=int(useful.sum()),seconds=elapsed,
                        nfe=100,projections_per_attempt=calls,peak_allocated_bytes=peak,peak_reserved_bytes=reserved)
                batchlog.append(entry)
                if not same:
                    atomic_json(DEST/f'failure_g{seed}.json',entry)
                    raise ValueError('Endpoint byte comparison failed')
        print('profile',seed,'batch',b+1,'of',len(label)//profile_config()['batch'],flush=True)
    save_csv(DEST/f'batches_g{seed}.csv',batchlog)
    atomic_json(DEST/f'receipt_g{seed}.json',dict(hardware=hw,weights=sha256(weights),protocol=sha256(DEST/'protocol.json'),
                batches_sha256=sha256(DEST/f'batches_g{seed}.csv'),repetitions=profile_config()['repetitions']))
    return batchlog


def main():
    import csv
    banks=mask_banks()
    values=[]
    for seed in profile_config()['seeds']:
        path=DEST/f'batches_g{seed}.csv'
        if not path.exists():profile(seed,banks)
        with path.open() as f:values.extend(csv.DictReader(f))
    summary=[]
    for seed,name,lazy in sorted({(r['seed'],r['method'],r['lazy']) for r in values}):
        subset=lambda n,l:[r for r in values if (r['seed'],r['method'],r['lazy'])==(seed,n,l)]
        group=subset(name,lazy)
        def tot(n,l):return sum(float(r['seconds']) for r in subset(n,l))
        sec=tot(name,lazy);op=name.split('_')[1]
        counts=[int(r['attempts']) for r in group]
        useful=sum(int(r['useful']) for r in group)
        paired={ (r['batch'],r['replicate']):float(r['seconds']) for r in subset(name,'False')}
        ratios=[float(r['seconds'])/paired[r['batch'],r['replicate']] for r in group]
        summary.append(dict(seed=seed,method=name,lazy=lazy,distinct_attempts=sum(counts)//profile_config()['repetitions'],
                    timed_attempts=sum(counts),useful_timed=useful,sec_per_attempt=sec/sum(counts),sec_per_useful=sec/useful,
                    ratio_to_eager=sec/tot(name,'False'),batch_ratio_min=min(ratios),batch_ratio_median=np.median(ratios),
                    batch_ratio_max=max(ratios),ratio_to_Final_equal=sec/tot('Final_equal','False'),
                    ratio_to_same_Final=sec/tot('Final_'+op,'False'),ratio_to_same_PD=sec/tot('PD_'+op,'False'),
                    projections=group[0]['projections_per_attempt'],nfe=100,endpoint_bytes_identical=all(r['all_bytes_identical']=='True' for r in group),
                    cuda_peak_allocated_bytes=max(int(r['peak_allocated_bytes']) for r in group)))
    save_csv(DEST/'profiles.csv',summary)
    atomic_json(DEST/'profile_complete.json',dict(status='verified',n_curves=len(summary),
                compared_constituent_coordinates_across_timed_repetitions=sum(int(r['coordinates_compared']) for r in values),
                protocol=sha256(DEST/'protocol.json'),results=sha256(DEST/'profiles.csv'),
                original_campaign_decision_unchanged=True))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
