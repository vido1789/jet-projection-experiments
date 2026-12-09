"""Prepare disjoint training sources and fit common denoisers for the PS gain experiment."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import workspace

from scripts.improvement_v2_train import train
from scripts.revision_jet_train import gpu_receipt
from src.constraints.energy_simplex_chart import encode_energy_amount
from src.data.transforms import MaskedStandardizer
from src.evaluation.improvement_v2 import physical_eligibility
from src.reproducibility import atomic_json, sha256

CONFIG = workspace.path('configs/ps_gain_20261123.json')
PLAN = json.loads(CONFIG.read_text())
WORK = workspace.path('runs/ps_gain_20261123')
OUT = workspace.path('results/ps_gain_20261123')


def load_training(cap):
    directory = workspace.path(PLAN['sources'][str(cap)])
    path = directory/'train.npz'
    signature = json.loads((directory/'manifest.json').read_text())['derived']['train']['file_sha256']
    if sha256(path) != signature:
        raise ValueError('Unexpected training archive')
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in ('x','mask','labels','ids')}


def prepare():
    sources = {cap:load_training(cap) for cap in PLAN['caps']}
    base = sources[30]
    if len(np.unique(base['ids'])) != len(base['ids']):
        raise ValueError('Duplicate native ID')
    for key in ('ids','labels'):
        np.testing.assert_array_equal(base[key], sources[150][key])
    eligible = {cap:physical_eligibility(src['x'],src['mask']) for cap,src in sources.items()}
    segments = {name:[] for name in ['real_source','calibration','calibration_audit','tune','validation','train']}
    for cl in range(5):
        indices = np.flatnonzero(base['labels'] == cl)
        order = np.random.default_rng(np.random.SeedSequence([PLAN['train_id_seed'],cl])).permutation(indices)
        start = 0
        for role,length in PLAN['split_sizes_per_class_before_physical_filter'].items():
            stop = len(order) if length == 'remainder' else start+length
            rows = order[start:stop]
            if role == 'real_source_pool':
                rows = rows[(eligible[30]&eligible[150])[rows]][:PLAN['real_source_rows_per_class']]
                if len(rows) != PLAN['real_source_rows_per_class']:
                    raise ValueError('Insufficient jointly physical real training rows')
                role = 'real_source'
            segments[role].extend(rows.tolist())
            start = stop
    concatenated = np.concatenate(list(segments.values()))
    if len(np.unique(concatenated)) != len(concatenated):
        raise ValueError('Training roles overlap')
    for cap,src in sources.items():
        dest = WORK/f'cap{cap}/coordinates'
        dest.mkdir(parents=True,exist_ok=False)
        chart = encode_energy_amount(src['x'],src['mask'])
        ids_by_role = {role:np.asarray(rows)[eligible[cap][rows]] for role,rows in segments.items()}
        fit = ids_by_role['train']
        norm = MaskedStandardizer.fit(chart[fit],src['mask'][fit])
        meta = norm.to_dict()
        meta.update(features=['eta_rel','phi_rel','energy_amount_rel'],definition='Linear constituent energy pt_rel*cosh(eta_rel). Fit only on unique active fit particles.')
        atomic_json(dest/'normalizer.json',meta)
        report = {}
        for role,rows in ids_by_role.items():
            mask = src['mask'][rows].astype(bool)
            labels = src['labels'][rows]
            ids = src['ids'][rows]
            standardized = norm.transform(chart[rows],mask).astype('float32')
            band = abs(chart[rows,:,2].sum(1)-1) <= PLAN['band']
            payload = dict(x_standardized=standardized,mask=mask,ids=ids,labels=labels)
            if role in ('train','validation'):
                payload = {key:np.concatenate((val,val[band])) for key,val in payload.items()}
                payload['labels'][len(rows):] += 5
            else:
                payload['x'] = src['x'][rows]
            path = dest/(role+'.npz')
            with path.open('xb') as fp:
                np.savez_compressed(fp,**payload)
            report[role] = dict(before_domain=len(segments[role]),unique_physical=len(rows),
                classes=np.bincount(labels,minlength=5).tolist(),band_classes=np.bincount(labels[band],minlength=5).tolist(),sha256=sha256(path))
        atomic_json(OUT/f'training/partitions_{cap}.json',dict(parts=report,normalizer=sha256(dest/'normalizer.json'),
                         source=sha256(workspace.path(PLAN['sources'][str(cap)])/'train.npz'),config_sha256=sha256(CONFIG),
                         no_reserved_features=True,shared_permutation=True))


def fit_model(cap,seed,pilot,resume):
    if cap != 30:
        raise ValueError("This paper trains JetNet30 only")
    device = gpu_receipt()
    settings = dict(PLAN['training'], seed=seed, data=str(workspace.relative(WORK/f'cap{cap}/coordinates')))
    path = WORK/f'cap{cap}/g{seed}'
    path.mkdir(exist_ok=True,parents=True)
    atomic_json(path/'settings.json',settings)
    receipt = train(settings,path/'fit',resume=resume,stop_after=50 if pilot else None)
    name = f'cap{cap}_g{seed}' + ('_pilot' if pilot else '')
    atomic_json(OUT/f'training/{name}.json',dict(device=device,summary=receipt,
        settings_sha256=sha256(path/'settings.json'),protocol_sha256=sha256(CONFIG)))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','fit'])
    p.add_argument('--seed',type=int,choices=PLAN['development_seeds'])
    p.add_argument('--cap',type=int,choices=[30])
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--resume',action='store_true')
    o = p.parse_args()
    if o.phase == 'prepare': prepare()
    else: fit_model(o.cap,o.seed,o.pilot,o.resume)
