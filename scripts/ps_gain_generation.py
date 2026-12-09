"""Execute paired original PS trajectories using frozen four-quarter recipes."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import workspace

import numpy as np
import torch
from scripts.improvement_v2_train import configure_backend
from scripts.revision_jet_train import gpu_receipt
from src.constraints.energy_simplex_chart import decode_energy_amount
from src.constraints.weighted_energy_simplex import TorchWeightedSimplex
from src.data.transforms import MaskedStandardizer
from src.models.diffusion import PointDenoiser, CosineDDPM
from src.reproducibility import atomic_json, sha256
from src.samplers.quarter_gain import sample_quarters

CONFIG=workspace.path('configs/ps_gain_generation_20261123.json')
PLAN=json.loads(CONFIG.read_text())
BASE=workspace.path('results/ps_gain_20261123')
OUT=BASE/'generation'
WORK=workspace.path('runs/ps_gain_20261123')
ZERO=[0.]*4
STAGES=['pulse','fixed','adaptive','development']


def read(path):
    return json.loads(path.read_text())


def save_npz(path, **values):
    tmp=path.with_suffix('.npz.partial')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,**values)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def arms(stage):
    if stage=='development':
        tuned=read(OUT/'selection.json')['winners']
        options={name:(name.split('_')[0],name.split('_')[1],a['gains']) for name,a in tuned.items()}
        for op in PLAN['operators']:
            for family in ('Final','PD'):
                options[family+'_'+op]=(family,op,ZERO)
        return {**options,'U':('U','equal',ZERO),'U_domain':('U_domain','equal',ZERO)}
    options={}
    for family in PLAN['families']:
        for op in PLAN['operators']:
            if stage=='adaptive':
                table=read(OUT/'adaptive_design.json')['families'][family+'_'+op]['schedules']
            else:
                table={k:v for k,v in PLAN['initial_schedules'].items()
                       if ((k in ['q1','q2','q3','q4','zero'])==(stage=='pulse'))}
            options.update({f'{family}_{op}_{k}':(family,op,value) for k,value in table.items()})
    return options


def mask_banks():
    records={}
    for cap in PLAN['caps']:
        path=WORK/f'cap{cap}/coordinates/train.npz'
        with np.load(path,allow_pickle=False) as data:
            labels,masks,ids=(data[k] for k in ('labels','mask','ids'))
        records[cap]=(labels,masks,ids)
    pools={}
    for cl in range(5):
        maps={cap:{str(i):j for j,i in enumerate(ids) if labels[j]==cl+5}
              for cap,(labels,m,ids) in records.items()}
        shared=sorted(set(maps[30]).intersection(maps[150]))
        if not shared:
            maps={cap:{str(i):j for j,i in enumerate(ids) if labels[j]==cl}
                  for cap,(labels,m,ids) in records.items()}
            shared=sorted(set(maps[30]).intersection(maps[150]))
        if not shared:raise ValueError('No paired training masks for class '+str(cl))
        pools[cl]=(np.asarray(shared),{cap:records[cap][1][[maps[cap][i] for i in shared]] for cap in PLAN['caps']})
    return pools


def paired_noise(cap, seed, stage, labels, indices, pools):
    bank=[];initial=[];paths=[];parents=[]
    base_seed=PLAN['sample_seed_development'] if stage=='development' else PLAN['sample_seed_tune']
    for cl,i in zip(labels,indices):
        rng=np.random.default_rng(np.random.SeedSequence([base_seed,seed,int(cl),int(i)]))
        ids,masks=pools[cl]
        j=rng.integers(len(ids))
        bank.append(masks[cap][j])
        parents.append(ids[j])
        initial.append(rng.standard_normal((150,3))[:cap].copy())
        paths.append(rng.standard_normal((100,150,3),dtype=np.float32)[:,:cap].copy())
    return np.stack(bank),np.stack(initial),np.stack(paths,axis=1),np.asarray(parents)


def generate(cap, seed, stage):
    if cap!=30:
        raise ValueError('Tuning is restricted to the primary capacity')
    if sha256(CONFIG)!=(OUT/'design.sha256').read_text().split()[0]:
        raise ValueError('Generation protocol changed')
    destination=OUT/stage/f'cap{cap}'/f'g{seed}'
    if (destination/'receipt.json').exists():
        rec=read(destination/'receipt.json')
        if any(sha256(destination/(k+'.npz'))!=v for k,v in rec['methods'].items()):raise ValueError('Previous output changed')
        return
    destination.mkdir(parents=True,exist_ok=True)
    hw=gpu_receipt()
    seed_dir=WORK/f'cap{cap}'/f'g{seed}'
    coordinate_dir=seed_dir.parent/'coordinates'
    settings=read(seed_dir/'settings.json')
    configure_backend(settings)
    checkpoint=seed_dir/'fit/checkpoints/best.pt'
    summary=read(seed_dir/'fit/summary.json')
    model_hash=sha256(checkpoint)
    if summary['checkpoint_sha256']!=model_hash or summary['status']!='finished':raise ValueError('Unsealed fit')
    checkpoint_content=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if checkpoint_content['weights_kind']!='ema' or checkpoint_content['data_sha256']['normalizer.json']!=sha256(coordinate_dir/'normalizer.json'):
        raise ValueError('Scaler or weights do not match the fit')
    model=PointDenoiser(**settings['model']).eval().cuda()
    model.load_state_dict(checkpoint_content['model'])
    spec=arms(stage)
    calibration=BASE/f'calibration/cap{cap}/g{seed}/variance.json'
    table=read(calibration)['variance']
    norm=MaskedStandardizer.from_dict(read(coordinate_dir/'normalizer.json'))
    kernel=CosineDDPM(100,device='cuda')
    n_class=PLAN['development_per_class'] if stage=='development' else PLAN['tune_per_class']
    batch_size=PLAN[f'sample_batch_{cap}']
    labels=np.tile(np.arange(5),n_class);indices=np.repeat(np.arange(n_class),5)
    ids=labels*100000+indices
    sort=np.lexsort((indices,labels))
    batch_records=[]
    output={m:np.empty((len(ids),cap,3),np.float64) for m in spec}
    masks=np.empty((len(ids),cap),bool);sources=np.empty(len(ids),dtype='<U24')
    pool=mask_banks()
    for b,offset in enumerate(range(0,len(ids),batch_size)):
        sl=slice(offset,min(offset+batch_size,len(ids)))
        mask,x,noise,source=paired_noise(cap,seed,stage,labels[sl],indices[sl],pool)
        masks[sl]=mask;sources[sl]=source
        m,x,noise=(torch.as_tensor(a,device='cuda') for a in (mask,x,noise))
        lab=torch.as_tensor(labels[sl],device='cuda');cond=lab+5
        project={'equal':TorchWeightedSimplex(norm,m),
                 'weighted':TorchWeightedSimplex(norm,m,lab,table)}
        if b==0:
            with torch.no_grad():
                for _ in range(4):
                    model(x.float(),torch.ones(len(m),device='cuda'),m,cond)
                for p in project.values():p(x,99)
            torch.cuda.synchronize()
        order=np.random.default_rng(np.random.SeedSequence([PLAN['sample_seed_order'],seed,b,STAGES.index(stage)])).permutation(sorted(spec))
        for method in order:
            family,operator,gains=spec[method]
            torch.cuda.synchronize()
            before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            state,calls=sample_quarters(model,kernel,x,noise,m,cond,project[operator],family,gains)
            arr=decode_energy_amount(norm.inverse(state.cpu().numpy(),mask),mask)
            torch.cuda.synchronize()
            sec=perf_counter()-start
            output[method][sl]=arr
            batch_records.append(dict(batch=b,method=str(method),seconds=sec,attempts=len(arr),nfe=100,
                projections=calls,cuda_start=before,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved()))
            del state
        print(cap,seed,stage,'batch',b+1,'of',(len(ids)+batch_size-1)//batch_size,flush=True)
    sums={}
    for name,arr in output.items():
        path=destination/(name+'.npz')
        save_npz(path,x=arr[sort],mask=masks[sort],labels=labels[sort],ids=ids[sort],mask_source_ids=sources[sort])
        sums[name]=sha256(path)
    if stage=='pulse':
        for op in PLAN['operators']:
            z=output[f'PSA_{op}_zero']
            for name in ['PSB','RELAX']:
                if not np.array_equal(z,output[f'{name}_{op}_zero']): raise ValueError('Zero identity failed')
    code={str(workspace.relative(p)):sha256(p) for p in [Path(__file__),workspace.path('src/samplers/quarter_gain.py'),workspace.path('src/constraints/weighted_energy_simplex.py')]}
    atomic_json(destination/'receipt.json',dict(cap=cap,seed=seed,stage=stage,protocol_sha256=sha256(CONFIG),
       checkpoint_sha256=model_hash,normalizer_sha256=sha256(coordinate_dir/'normalizer.json'),variance_sha256=sha256(calibration),
       recipes=spec,methods=sums,batches=batch_records,hardware=hw,source=code,attempts_per_arm=len(ids),
       paired_bank_sizes=[len(pool[cl][0]) for cl in range(5)],reference_features_read=False,
       selection_sha256=sha256(OUT/'selection.json') if stage=='development' else None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=STAGES)
    p.add_argument('--cap',type=int,choices=[30],default=30)
    p.add_argument('--seed',type=int,required=True,choices=PLAN['seeds'])
    a=p.parse_args()
    generate(a.cap,a.seed,a.stage)
