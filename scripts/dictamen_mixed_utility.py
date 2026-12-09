"""Train source-specific classifiers on paired four-regime JetNet30 samples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter, process_time, sleep
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.workspace import path as workspace_path, relative as workspace_relative
import numpy as np
import torch
from scripts import jetnet30_mass_utility as old
from scripts import ps_gain_utility as primary
from scripts import improvement_v2_utility as training
from scripts.utility_support import checked, read_npz
from scripts.utility_support import auc_influence, paired_draws, write_csv
from src.evaluation.classifier_metrics import multiclass_metrics
from src.evaluation.improvement_v2 import physical_eligibility
from src.evaluation.utility_training import atomic_torch
from src.reproducibility import atomic_json, sha256
CONFIG = workspace_path('configs/dictamen_mixed_utility.json')
PLAN = primary.read(CONFIG)
OUT = workspace_path('results/dictamen_mixed_utility')
WORK = workspace_path('runs/dictamen_mixed_utility')
BREADTH = workspace_path('results/dictamen_breadth')
BRIDGE = workspace_path('results/dictamen_bridge')
ARMS = PLAN['pipelines']
GEN = PLAN['generator_seeds']
ARCH = PLAN['architectures']
SEEDS = PLAN['classifier_seeds']
REGIMES = PLAN['regimes_in_order']
FIELDS = primary.FIELDS

def source(gen, arm, regime):
    (geometry, family) = arm.split('_')
    if geometry == 'bridge':
        return BRIDGE / f'g{gen}' / regime / f'{family}_bridge.npz'
    if regime == 'box':
        geometry = 'uniform'
    return BREADTH / f'g{gen}' / regime / f'{geometry}_{family}.npz'

def freeze():
    receipt = OUT / 'design.json'
    paths = [CONFIG, Path(__file__), old.CONFIG, workspace_path(old.DESIGN['settings']), workspace_path('scripts/improvement_v2_utility.py'), workspace_path('scripts/utility_support.py'), workspace_path('src/evaluation/utility_training.py'), workspace_path('src/evaluation/classifier_metrics.py'), workspace_path('configs/dictamen_breadth.json'), workspace_path('configs/dictamen_bridge.json'), BREADTH / 'validation.json', BREADTH / 'freeze.json']
    protocol = OUT / 'protocol.json'
    if not protocol.exists():
        atomic_json(protocol, dict(sha256=sha256(CONFIG), utc=primary.utc()))
    checked(CONFIG, primary.read(protocol)['sha256'])
    hashes = {str(workspace_relative(p)): sha256(p) for p in paths}
    if receipt.exists():
        if primary.read(receipt)['files'] != hashes:
            raise ValueError('Frozen implementation changed')
    else:
        if WORK.exists():
            raise FileExistsError('Unexpected pre-existing fits')
        atomic_json(receipt, dict(utc=primary.utc(), files=hashes, new_fits_started=0))

def partition(labels, ids, regime_index):
    lo = 64 * regime_index
    (fit, monitor) = ([], [])
    for label in range(5):
        idx = np.flatnonzero(labels == label)
        np.testing.assert_array_equal(ids[idx], 100000 * label + np.arange(256))
        fit.extend(idx[lo:lo + 48])
        monitor.extend(idx[lo + 48:lo + 64])
    return (np.array(fit), np.array(monitor))

def prepare(gen, arm):
    folder = OUT / 'sources' / f'g{gen}' / arm
    receipt = folder / 'receipt.json'
    if receipt.exists():
        old_hash = primary.read(receipt)['outputs']
        for (name, digest) in old_hash.items():
            checked(folder / name, digest)
        return True
    paths = [source(gen, arm, r) for r in REGIMES]
    peers = [source(gen, 'uniform_PD', r) for r in REGIMES]
    if not all(((p.parent / 'samples.json').exists() for p in paths + peers)):
        return False
    pools = {'train': [], 'monitor': []}
    hashes = {}
    for (r, (path, peer)) in enumerate(zip(paths, peers)):
        for p in (path, peer):
            sig = primary.read(p.parent / 'samples.json')['files'][p.name]
            checked(p, sig)
            hashes[str(workspace_relative(p))] = sig
        data = read_npz(path)
        base = read_npz(peer)
        for name in ('ids', 'labels', 'mask', 'mask_source_ids'):
            np.testing.assert_array_equal(data[name], base[name])
        (a, b) = partition(data['labels'], data['ids'], r)
        for (key, ix) in (('train', a), ('monitor', b)):
            example = training.subset({k: data[k] for k in FIELDS}, ix)
            if not physical_eligibility(example['x'], example['mask']).all():
                raise ValueError(f'Ineligible source {path}')
            if r:
                x = example['x'].astype(float)
                E = (example['mask'] * x[..., 2] * np.cosh(x[..., 0])).sum(axis=1)
                if max(abs(E - [0.9, 0.95, 1.0][r - 1])) > 2e-08:
                    raise ValueError(f'Energy failure {path}')
            pools[key].append(example)
    folder.mkdir(parents=True, exist_ok=True)
    outputs = {}
    roles = {}
    for (role, parts) in pools.items():
        joined = {k: np.concatenate([d[k] for d in parts]) for k in FIELDS}
        ids = joined['ids']
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f'Repeated noise key in {role}')
        roles[role] = ids
        p = folder / f'{role}.npz'
        primary.npz_atomic(p, **joined)
        outputs[p.name] = sha256(p)
    if np.intersect1d(roles['train'], roles['monitor']).size:
        raise ValueError('Shared noise across roles')
    atomic_json(receipt, dict(inputs=hashes, outputs=outputs, train_n=len(roles['train']), monitor_n=len(roles['monitor']), utc=primary.utc()))
    return True

def tasks():
    return [(arm, g, arch, s) for g in GEN for arm in ARMS for s in SEEDS for arch in ARCH]

def fit_one(t):
    (arm, g, arch, s) = t
    key = primary.key(t)
    folder = WORK / key
    record = OUT / 'fits' / f'{key}.json'
    folder.mkdir(parents=True, exist_ok=True)
    with training.task_lock(folder):
        if record.exists():
            checked(folder / 'model.pt', primary.read(record)['model_sha256'])
            return
        training.configure_torch(1)
        base = OUT / 'sources' / f'g{g}' / arm
        signatures = primary.read(base / 'receipt.json')['outputs']
        (train, mon) = (read_npz(checked(base / f'{r}.npz', signatures[f'{r}.npz'])) for r in ('train', 'monitor'))
        settings = primary.read(workspace_path(old.DESIGN['settings']))['utility'][arch]
        context = dict(source_id=key, protocol_sha256=sha256(OUT / 'design.json'), dataset_sha256=sha256(base / 'receipt.json'))
        pipeline = training.train_part_pipeline if arch == 'part' else training.train_omni_pipeline
        (wall, cpu) = (perf_counter(), process_time())
        (bundle, stages) = pipeline(train, mon, settings, s, folder, context, 'cpu')
        atomic_torch(folder / 'model.pt', bundle)
        atomic_json(record, dict(**context, stages=stages, seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu, device='cpu', threads=1, torch=torch.__version__, model_sha256=sha256(folder / 'model.pt')))

def reference():
    path = checked(BREADTH / 'validation.npz', primary.read(BREADTH / 'validation.json')['file_sha256'])
    raw = read_npz(path, FIELDS)
    return training.subset(raw, np.flatnonzero(physical_eligibility(raw['x'], raw['mask'])))

def predict(t):
    training.configure_torch(1)
    key = primary.key(t)
    target = reference()
    path = OUT / 'predictions' / f'{key}.npz'
    digest = primary.read(OUT / 'fit_seal.json')['models'][key]
    if path.exists():
        existing = read_npz(path)
        if str(existing['model_sha256']) != digest:
            raise ValueError(key)
        np.testing.assert_array_equal(existing['ids'], target['ids'])
        return
    model = torch.load(checked(WORK / key / 'model.pt', digest), map_location='cpu', weights_only=True)
    (pred, _) = training.predict_new(model, target, 'cpu')
    primary.npz_atomic(path, probabilities=pred, ids=target['ids'], labels=target['labels'], model_sha256=np.array(digest))

def run(workers):
    freeze()
    pending = set(tasks())
    while pending:
        ready = {(g, arm) for (g, arm) in {(t[1], t[0]) for t in pending} if prepare(g, arm)}
        batch = [t for t in tasks() if t in pending and (t[1], t[0]) in ready]
        if not batch:
            sleep(15)
            continue
        print('Fitting or verifying', len(batch), 'classifiers', flush=True)
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(fit_one, batch))
        pending.difference_update(batch)
    models = {}
    for t in tasks():
        key = primary.key(t)
        sig = primary.read(OUT / 'fits' / f'{key}.json')['model_sha256']
        checked(WORK / key / 'model.pt', sig)
        models[key] = sig
    seal = OUT / 'fit_seal.json'
    if seal.exists():
        if primary.read(seal)['models'] != models:
            raise ValueError('Unexpected prior model collection')
    else:
        atomic_json(seal, dict(utc=primary.utc(), models=models))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(predict, tasks()))
    summarize()

def summarize():
    ref = reference()
    (cells, scores, hashes) = ([], {}, {})
    models = primary.read(OUT / 'fit_seal.json')['models']
    for task in tasks():
        key = primary.key(task)
        f = OUT / 'predictions' / f'{key}.npz'
        d = read_npz(f)
        for k in ('ids', 'labels'):
            np.testing.assert_array_equal(ref[k], d[k])
        if str(d['model_sha256']) != models[key]:
            raise ValueError(key)
        (auc, inf) = auc_influence(ref['labels'], d['probabilities'])
        metric = multiclass_metrics(ref['labels'], d['probabilities'], ['g', 'q', 't', 'w', 'z'])
        np.testing.assert_allclose(auc, metric['auc_ovr_macro'], rtol=0, atol=1e-12)
        scores[task] = (auc, inf)
        hashes[key] = sha256(f)
        cells.append(dict(arm=task[0], generator=task[1], arch=task[2], seed=task[3], auc=auc, balanced_accuracy=metric['balanced_accuracy']))
    contrasts = [(arch, a, b) for arch in ARCH for (a, b) in PLAN['contrasts']]
    vals = np.empty((len(GEN), len(SEEDS), len(contrasts)))
    infl = np.empty((*vals.shape, len(ref['ids'])))
    for (k, (arch, a, b)) in enumerate(contrasts):
        for (i, g) in enumerate(GEN):
            for (j, s) in enumerate(SEEDS):
                (av, ai) = scores[a, g, arch, s]
                (bv, bi) = scores[b, g, arch, s]
                (vals[i, j, k], infl[i, j, k]) = (av - bv, ai - bi)
    (draws, _) = paired_draws(vals, infl, 20000, 281953)
    primary.npz_atomic(OUT / 'draws.npz', crossed=draws)
    rows = []
    for (k, (arch, a, b)) in enumerate(contrasts):
        low = float(np.quantile(draws[:, k], 0.05 / len(contrasts)))
        rows.append(dict(architecture=arch, candidate=a, control=b, delta=vals[:, :, k].mean(), lower=low, noninferior=low > -0.01, positive=low > 0))
    write_csv(OUT / 'contrasts.csv', rows)
    write_csv(OUT / 'cells.csv', cells)
    atomic_json(OUT / 'audit.json', dict(utc=primary.utc(), models=len(cells), comparisons=len(rows), estimand='physical validation across energies, common IDs', class_counts=np.bincount(ref['labels']).tolist(), ids_sha256=training.ids_hash(ref['ids']), input_seal=sha256(OUT / 'design.json'), probabilities=hashes, outputs={p: sha256(OUT / p) for p in ('cells.csv', 'contrasts.csv', 'draws.npz')}, test_used=False))
if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=['run', 'freeze', 'summarize'])
    cli.add_argument('--workers', type=int, default=1)
    options = cli.parse_args()
    if options.stage == 'run':
        run(options.workers)
    elif options.stage == 'freeze':
        freeze()
    else:
        summarize()
