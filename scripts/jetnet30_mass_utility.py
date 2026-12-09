"""Run the article's descriptive Q2 utility comparison with the original classifier pipelines."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time
import json
import os
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.workspace import path as workspace_path, relative as workspace_relative
import numpy as np
import torch
from scripts import ps_gain_utility as primary
from scripts import improvement_v2_utility as training
from scripts.utility_support import checked, read_npz
from scripts.utility_support import auc_influence, paired_draws, write_csv
from src.evaluation.classifier_metrics import multiclass_metrics
from src.evaluation.improvement_v2 import physical_eligibility
from src.evaluation.utility_training import atomic_torch
from src.reproducibility import atomic_json, sha256
CONFIG = workspace_path('configs/jetnet30_mass_utility.json')
DESIGN = json.loads(CONFIG.read_text())
STUDY = workspace_path('results/jetnet30_mass_tradeoff')
OUT = STUDY / 'utility'
WORK = workspace_path('runs/jetnet30_mass_tradeoff_utility')
METHODS = [DESIGN['candidate'], *DESIGN['controls']]
SEEDS = DESIGN['generators']
CLF_SEEDS = DESIGN['classifier_seeds']
ARCH = DESIGN['architectures']

def tasks():
    return [(m, g, a, s) for g in SEEDS for m in METHODS for s in CLF_SEEDS for a in ARCH]

def source(method, seed):
    return STUDY / f'g{seed}' / f'{method}.npz'

def in_band_target():
    raw = read_npz(workspace_path(DESIGN['validation']), primary.FIELDS)
    ok = physical_eligibility(raw['x'], raw['mask'])
    x = raw['x'].astype(float)
    energy = np.where(raw['mask'], x[..., 2] * np.cosh(x[..., 0]), 0.0).sum(axis=1)
    ref = training.subset(raw, np.flatnonzero(ok & (np.abs(energy - 1) <= 0.025)))
    old = read_npz(workspace_path(DESIGN['historical_target']))
    for field in ('ids', 'labels'):
        np.testing.assert_array_equal(ref[field], old[field][old['band']])
    if len(ref['ids']) != 5240 or len(set(ref['ids'].tolist())) != len(ref['ids']):
        raise ValueError('Unexpected validation population')
    return ref

def freeze():
    out = OUT / 'design.json'
    if out.exists():
        sealed()
        return
    if WORK.exists() or OUT.exists():
        raise FileExistsError('An output predates the utility seal')
    historical = primary.config()
    assert historical['classifier_seeds'] == CLF_SEEDS and historical['architectures'] == ARCH
    for name in ('train_per_class', 'monitor_per_class', 'settings'):
        assert historical[name] == DESIGN[name]
    checked(workspace_path(DESIGN['settings']), historical['settings_sha256'])
    files = [CONFIG, Path(__file__), workspace_path(DESIGN['historical_protocol']), workspace_path(DESIGN['settings']), workspace_path(DESIGN['historical_target']), workspace_path(DESIGN['validation']), STUDY / 'selection.json', workspace_path('scripts/ps_gain_utility.py'), workspace_path('scripts/improvement_v2_utility.py'), workspace_path('scripts/utility_support.py'), workspace_path('src/evaluation/classifier_metrics.py'), workspace_path('src/evaluation/utility_training.py')]
    selection = primary.read(STUDY / 'selection.json')
    if any((selection['arms'][arm][1] != [0, 0.3, 0, 0] for arm in ('PSA_mass', 'RELAX_mass'))):
        raise ValueError('The candidate and relaxation must use the same Q2 pulse')
    checks = {}
    for g in SEEDS:
        receipt = STUDY / f'g{g}/samples.json'
        files.append(receipt)
        expected = primary.read(receipt)
        baseline = None
        for arm in METHODS:
            p = source(arm, g)
            checked(p, expected['files'][p.name])
            files.append(p)
            d = read_npz(p, (*primary.FIELDS, 'mask_source_ids'))
            identity = {k: d[k] for k in ('mask', 'ids', 'labels', 'mask_source_ids')}
            if baseline is None:
                baseline = identity
            else:
                for k in identity:
                    np.testing.assert_array_equal(identity[k], baseline[k])
            (train, mon) = primary.split(d, 30, DESIGN)
            if np.intersect1d(train['ids'], mon['ids']).size:
                raise ValueError('Train/monitor overlap')
            x = d['x']
            energy = np.where(d['mask'], x[..., 2] * np.cosh(x[..., 0]), 0.0).sum(axis=1)
            if not (physical_eligibility(x, d['mask']).all() and np.abs(x[..., :2])[d['mask'].astype(bool)].max() <= 1 + 1e-09 and (max(np.abs(energy - 1)) <= 2e-08)):
                raise ValueError('Ineligible source ' + str(p))
            checks[f'{g}/{arm}'] = dict(attempts=len(x), train_ids=training.ids_hash(train['ids']), monitor_ids=training.ids_hash(mon['ids']), donor_ids=training.ids_hash(d['mask_source_ids']), max_energy_error=float(max(abs(energy - 1))))
    ref = in_band_target()
    atomic_json(out, dict(utc=primary.utc(), files={str(workspace_relative(p)): sha256(p) for p in files}, sources=checks, validation_ids=training.ids_hash(ref['ids']), validation_rows=len(ref['ids']), planned_fits=len(tasks()), model_fits_started=0, test_features_read=False))

def sealed():
    seal = primary.read(OUT / 'design.json')
    for (name, digest) in seal['files'].items():
        checked(workspace_path(name), digest)
    return seal

def fit(task):
    (arm, seed, arch, classifier) = task
    key = primary.key(task)
    folder = WORK / key
    receipt = OUT / 'fits' / (key + '.json')
    folder.mkdir(parents=True, exist_ok=True)
    with training.task_lock(folder):
        if receipt.exists():
            checked(folder / 'model.pt', primary.read(receipt)['model_sha256'])
            return
        training.configure_torch(1)
        p = source(arm, seed)
        sig = sha256(p)
        (train, mon) = primary.split(read_npz(p, primary.FIELDS), 30, DESIGN)
        stats = primary.read(OUT / 'design.json')['sources'][f'{seed}/{arm}']
        if training.ids_hash(train['ids']) != stats['train_ids'] or training.ids_hash(mon['ids']) != stats['monitor_ids']:
            raise ValueError('Frozen split differs')
        settings = primary.read(workspace_path(DESIGN['settings']))['utility'][arch]
        pipeline = training.train_part_pipeline if arch == 'part' else training.train_omni_pipeline
        context = dict(source_id=key, protocol_sha256=sha256(OUT / 'design.json'), dataset_sha256=sig)
        (before, cpu) = (perf_counter(), process_time())
        (bundle, stages) = pipeline(train, mon, settings, classifier, folder, context, 'cpu')
        (wall, cpu) = (perf_counter() - before, process_time() - cpu)
        atomic_torch(folder / 'model.pt', bundle)
        atomic_json(receipt, dict(source=arm, generator=seed, architecture=arch, classifier_seed=classifier, **stats, **context, device='cpu', threads=1, wall_seconds=wall, cpu_seconds=cpu, torch=torch.__version__, stages=stages, model_sha256=sha256(folder / 'model.pt')))

def evaluate(task):
    training.configure_torch(1)
    key = primary.key(task)
    fit_record = primary.read(OUT / 'fits' / (key + '.json'))
    bundle = checked(WORK / key / 'model.pt', fit_record['model_sha256'])
    ref = in_band_target()
    path = OUT / 'predictions' / (key + '.npz')
    if path.exists():
        d = read_npz(path)
        np.testing.assert_array_equal(d['ids'], ref['ids'])
        np.testing.assert_array_equal(d['labels'], ref['labels'])
    else:
        model = torch.load(bundle, map_location='cpu', weights_only=True)
        (probs, _) = training.predict_new(model, ref, 'cpu')
        primary.npz_atomic(path, probabilities=probs, ids=ref['ids'], labels=ref['labels'])

def batch(fn, workers):
    sealed()
    if fn is evaluate:
        model_hashes = {primary.key(t): primary.read(OUT / 'fits' / (primary.key(t) + '.json'))['model_sha256'] for t in tasks()}
        seal = OUT / 'fit_seal.json'
        if seal.exists():
            assert primary.read(seal)['models'] == model_hashes
        else:
            atomic_json(seal, dict(utc=primary.utc(), models=model_hashes))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fn, tasks()))

def summarize():
    sealed()
    ref = in_band_target()
    (probs, cells, predictions) = ({}, [], {})
    for task in tasks():
        (m, g, a, s) = task
        k = primary.key(task)
        receipt = primary.read(OUT / 'fits' / (k + '.json'))
        path = OUT / 'predictions' / (k + '.npz')
        data = read_npz(path)
        for field in ('ids', 'labels'):
            np.testing.assert_array_equal(data[field], ref[field])
        pred = data['probabilities']
        (auc, influence) = auc_influence(ref['labels'], pred)
        metrics = multiclass_metrics(ref['labels'], pred, ['g', 'q', 't', 'w', 'z'])
        np.testing.assert_allclose(auc, metrics['auc_ovr_macro'], atol=1e-12, rtol=0)
        probs[task] = (auc, influence)
        predictions[k] = sha256(path)
        cells.append(dict(method=m, generator=g, architecture=a, classifier_seed=s, auc=auc, balanced_accuracy=metrics['balanced_accuracy'], train_seconds=receipt['wall_seconds'], cpu_seconds=receipt['cpu_seconds'], prediction_sha256=predictions[k]))
    arms = [(a, m) for a in ARCH for m in DESIGN['controls']]
    values = np.empty((len(SEEDS), len(CLF_SEEDS), len(arms)))
    h = np.empty((*values.shape, len(ref['ids'])))
    for (i, g) in enumerate(SEEDS):
        for (j, s) in enumerate(CLF_SEEDS):
            for (k, (a, ctrl)) in enumerate(arms):
                (x, hx) = probs[DESIGN['candidate'], g, a, s]
                (y, hy) = probs[ctrl, g, a, s]
                (values[i, j, k], h[i, j, k]) = (x - y, hx - hy)
    (draws, fixed) = paired_draws(values, h, DESIGN['bootstrap_replicates'], DESIGN['bootstrap_seed'])
    rows = []
    for (k, (a, ctrl)) in enumerate(arms):
        lower = float(np.quantile(draws[:, k], 0.05 / len(arms)))
        rows.append(dict(architecture=a, control=ctrl, delta=values[:, :, k].mean(), lower=lower, ci95_lo=np.quantile(draws[:, k], 0.025), ci95_hi=np.quantile(draws[:, k], 0.975), noninferior=lower > -0.01, favors_ps=lower > 0))
    write_csv(OUT / 'cells.csv', cells)
    write_csv(OUT / 'contrasts.csv', rows)
    if not (OUT / 'draws.npz').exists():
        primary.npz_atomic(OUT / 'draws.npz', crossed=draws, fixed=fixed)
    else:
        np.testing.assert_array_equal(read_npz(OUT / 'draws.npz')['crossed'], draws)
    atomic_json(OUT / 'audit.json', dict(fits=len(cells), reference_rows=len(ref['ids']), test_features_read=False, training_wall_seconds_sum=sum((r['train_seconds'] for r in cells)), family=len(arms), probabilities=predictions, outputs={n: sha256(OUT / n) for n in ('cells.csv', 'contrasts.csv', 'draws.npz')}))
    return rows
if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=('freeze', 'fit', 'evaluate', 'summarize'))
    cli.add_argument('--workers', type=int, default=1)
    args = cli.parse_args()
    if args.stage == 'freeze':
        freeze()
    elif args.stage == 'fit':
        batch(fit, args.workers)
    elif args.stage == 'evaluate':
        batch(evaluate, args.workers)
    else:
        summarize()
