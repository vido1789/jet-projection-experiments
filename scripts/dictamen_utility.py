"""Matched Q2/Q3 classifier training and transfer across the energy-band boundary."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter, process_time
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
from src.evaluation.improvement_v2 import physical_eligibility
from src.evaluation.classifier_metrics import multiclass_metrics
from src.evaluation.utility_training import atomic_torch
from src.reproducibility import atomic_json, sha256
CONFIG = workspace_path('configs/dictamen_utility.json')
DESIGN = primary.read(CONFIG)
OUT = workspace_path('results/dictamen_utility')
WORK = workspace_path('runs/dictamen_utility')
NEW = DESIGN['new_sources']
ARMS = NEW + DESIGN['archived_sources']
GEN = DESIGN['generators']
SEEDS = DESIGN['classifier_seeds']
ARCH = DESIGN['architectures']

def tasks(arms):
    return [(arm, gen, arch, seed) for gen in GEN for arm in arms for seed in SEEDS for arch in ARCH]

def model_record(task):
    arm = task[0]
    key = primary.key(task)
    (record_root, model_root) = (OUT, WORK) if arm in NEW else (old.OUT, old.WORK)
    return (record_root / 'fits' / f'{key}.json', model_root / key / 'model.pt')

def reference():
    archive = read_npz(workspace_path(old.DESIGN['historical_target']))
    raw = read_npz(workspace_path(old.DESIGN['validation']), primary.FIELDS)
    selected = training.subset(raw, np.flatnonzero(physical_eligibility(raw['x'], raw['mask'])))
    for field in ('labels', 'ids'):
        np.testing.assert_array_equal(selected[field], archive[field])
    x = selected['x'].astype(float)
    energy = np.where(selected['mask'], x[..., 2] * np.cosh(x[..., 0]), 0).sum(axis=1)
    band = abs(energy - 1) <= 0.025
    np.testing.assert_array_equal(band, archive['band'])
    if len(band) != 10237 or band.sum() != 5240 or len(set(selected['ids'])) != len(band):
        raise ValueError('Unexpected validation population')
    return (selected, band)

def freeze():
    path = OUT / 'design.json'
    if path.exists():
        verify()
        return
    if WORK.exists() or (OUT / 'fits').exists():
        raise FileExistsError('New fits predate seal')
    old.sealed()
    files = [CONFIG, Path(__file__), old.CONFIG, old.OUT / 'design.json', old.OUT / 'fit_seal.json', workspace_path(old.DESIGN['settings']), workspace_path(old.DESIGN['validation']), workspace_path(old.DESIGN['historical_target']), workspace_path('scripts/ps_gain_utility.py'), workspace_path('scripts/jetnet30_mass_utility.py'), workspace_path('scripts/improvement_v2_utility.py'), workspace_path('scripts/utility_support.py'), workspace_path('src/evaluation/utility_training.py')]
    for gen in GEN:
        receipt = old.STUDY / f'g{gen}' / 'samples.json'
        files.append(receipt)
        previous = None
        for arm in ARMS:
            p = old.source(arm, gen)
            files.append(checked(p, primary.read(receipt)['files'][p.name]))
            d = read_npz(p, (*primary.FIELDS, 'mask_source_ids'))
            ident = [d[f] for f in ('mask', 'labels', 'ids', 'mask_source_ids')]
            if previous is not None:
                for (lhs, rhs) in zip(previous, ident):
                    np.testing.assert_array_equal(lhs, rhs)
            previous = ident
            if not physical_eligibility(d['x'], d['mask']).all():
                raise ValueError(p)
            (fit, monitor) = primary.split(d, 30, old.DESIGN)
            if np.intersect1d(fit['ids'], monitor['ids']).size:
                raise ValueError('Training and monitoring attempts overlap')
    prior = primary.read(old.OUT / 'fit_seal.json')['models']
    for task in tasks(DESIGN['archived_sources']):
        (r, p) = model_record(task)
        checked(p, prior[primary.key(task)])
        files.extend([r, checked(p, primary.read(r)['model_sha256'])])
    atomic_json(path, dict(utc=primary.utc(), files={str(workspace_relative(f)): sha256(f) for f in files}, new_fits_started=0, planned_new_fits=len(tasks(NEW)), test_features_read=False))

def verify():
    for (name, digest) in primary.read(OUT / 'design.json')['files'].items():
        checked(workspace_path(name), digest)

def fit_one(task):
    (arm, gen, arch, seed) = task
    (record, path) = model_record(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    with training.task_lock(path.parent):
        if record.exists():
            checked(path, primary.read(record)['model_sha256'])
            return
        training.configure_torch(1)
        source = old.source(arm, gen)
        (train, mon) = primary.split(read_npz(source, primary.FIELDS), 30, old.DESIGN)
        context = dict(source_id=primary.key(task), protocol_sha256=sha256(OUT / 'design.json'), dataset_sha256=sha256(source))
        settings = primary.read(workspace_path(old.DESIGN['settings']))['utility'][arch]
        pipeline = training.train_part_pipeline if arch == 'part' else training.train_omni_pipeline
        (t, cpu) = (perf_counter(), process_time())
        (bundle, stages) = pipeline(train, mon, settings, seed, path.parent, context, 'cpu')
        atomic_torch(path, bundle)
        atomic_json(record, dict(**context, source=arm, generator=gen, classifier_seed=seed, architecture=arch, model_sha256=sha256(path), wall_seconds=perf_counter() - t, cpu_seconds=process_time() - cpu, device='cpu', threads=1, torch=torch.__version__, train_ids=training.ids_hash(train['ids']), monitor_ids=training.ids_hash(mon['ids']), stages=stages))

def predict_one(task):
    training.configure_torch(1)
    key = primary.key(task)
    (record, path) = model_record(task)
    digest = primary.read(OUT / 'fit_seal.json')['models'][key]
    if primary.read(record)['model_sha256'] != digest:
        raise ValueError(key)
    (target, band) = reference()
    file = OUT / 'predictions' / f'{key}.npz'
    if file.exists():
        prior = read_npz(file)
        np.testing.assert_array_equal(prior['ids'], target['ids'])
        if str(prior['model_sha256']) != digest:
            raise ValueError(key)
        return
    model = torch.load(checked(path, digest), weights_only=True, map_location='cpu')
    (probs, _) = training.predict_new(model, target, 'cpu')
    if probs.shape != (len(band), 5) or not np.isfinite(probs).all():
        raise ValueError(key)
    primary.npz_atomic(file, probabilities=probs, ids=target['ids'], labels=target['labels'], model_sha256=np.array(digest))

def batch(stage, workers):
    verify()
    seq = tasks(NEW if stage == 'fit' else ARMS)
    if stage == 'predict':
        hashes = {}
        for task in seq:
            (r, p) = model_record(task)
            digest = primary.read(r)['model_sha256']
            checked(p, digest)
            hashes[primary.key(task)] = digest
        path = OUT / 'fit_seal.json'
        if path.exists():
            if primary.read(path)['models'] != hashes:
                raise ValueError('Model seal changed')
        else:
            atomic_json(path, dict(utc=primary.utc(), models=hashes))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit_one if stage == 'fit' else predict_one, seq))

def summarize():
    verify()
    (target, band) = reference()
    (cells, rows, hashes) = ([], [], {})
    for (j, (population, use)) in enumerate(zip(DESIGN['cohorts'], (band, ~band))):
        labels = target['labels'][use]
        scores = {}
        for task in tasks(ARMS):
            key = primary.key(task)
            path = OUT / 'predictions' / f'{key}.npz'
            data = read_npz(path)
            np.testing.assert_array_equal(data['ids'], target['ids'])
            np.testing.assert_array_equal(data['labels'], target['labels'])
            if str(data['model_sha256']) != primary.read(OUT / 'fit_seal.json')['models'][key]:
                raise ValueError(key)
            hashes[key] = sha256(path)
            probs = data['probabilities'][use]
            (auc, inf) = auc_influence(labels, probs)
            metric = multiclass_metrics(labels, probs, ['g', 'q', 't', 'w', 'z'])
            np.testing.assert_allclose(auc, metric['auc_ovr_macro'], rtol=0, atol=1e-12)
            scores[task] = (auc, inf)
            (arm, gen, arch, seed) = task
            cells.append(dict(population=population, source=arm, generator=gen, architecture=arch, seed=seed, rows=len(labels), auc=auc, balanced_accuracy=metric['balanced_accuracy']))
        contrasts = [(arch, a, b) for arch in ARCH for (a, b) in DESIGN['pairs']]
        values = np.empty((len(GEN), len(SEEDS), len(contrasts)))
        inf = np.empty((*values.shape, len(labels)))
        for (k, (arch, a, b)) in enumerate(contrasts):
            for (gi, g) in enumerate(GEN):
                for (si, s) in enumerate(SEEDS):
                    (av, ai) = scores[a, g, arch, s]
                    (bv, bi) = scores[b, g, arch, s]
                    (values[gi, si, k], inf[gi, si, k]) = (av - bv, ai - bi)
        (draws, _) = paired_draws(values, inf, DESIGN['replicates'], DESIGN['bootstrap_seed'] + j)
        primary.npz_atomic(OUT / f'draws_{population}.npz', crossed=draws)
        for (k, (arch, a, b)) in enumerate(contrasts):
            lower = np.quantile(draws[:, k], 0.05 / (len(contrasts) * len(DESIGN['cohorts'])))
            rows.append(dict(population=population, architecture=arch, candidate=a, control=b, delta=values[:, :, k].mean(), lower=lower, noninferior=bool(lower > -0.01), positive=bool(lower > 0)))
    write_csv(OUT / 'cells.csv', cells)
    write_csv(OUT / 'contrasts.csv', rows)
    atomic_json(OUT / 'audit.json', dict(utc=primary.utc(), new_fits=len(tasks(NEW)), reused=len(tasks(DESIGN['archived_sources'])), class_counts={p: np.bincount(target['labels'][m], minlength=5).tolist() for (p, m) in zip(DESIGN['cohorts'], (band, ~band))}, rows=len(cells), comparisons=len(rows), predictions=hashes, outputs={p: sha256(OUT / p) for p in ('cells.csv', 'contrasts.csv', 'draws_band.npz', 'draws_outside.npz')}, reserved_features_read=False))
if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=['freeze', 'fit', 'predict', 'summarize'])
    cli.add_argument('--workers', type=int, default=1)
    args = cli.parse_args()
    if args.stage == 'freeze':
        freeze()
    elif args.stage in ('fit', 'predict'):
        batch(args.stage, args.workers)
    else:
        summarize()
