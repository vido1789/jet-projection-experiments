"""Original JetNet30 classifier study; PS-C is stored as RELAX in archived inputs."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import platform
import resource
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time, sleep
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.workspace import path as workspace_path, relative as workspace_relative
import numpy as np
import torch
from scripts import improvement_v2_utility as util
from scripts.utility_support import gpu_idle
from scripts.utility_support import checked, read_npz
from src.evaluation.classifier_metrics import multiclass_metrics
from src.evaluation.improvement_v2 import physical_eligibility
from src.evaluation.utility_training import atomic_torch
from src.reproducibility import atomic_json, sha256
CONFIG = workspace_path('configs/ps_gain_utility_20261123.json')
OUT = workspace_path('results/ps_gain_20261123/utility')
WORK = workspace_path('runs/ps_gain_utility_20261123')
FIELDS = ('x', 'mask', 'labels', 'ids')

def read(path):
    return json.loads(path.read_text())

def utc():
    return datetime.now(timezone.utc).isoformat()

def freeze():
    design = read(CONFIG)
    paths = [CONFIG, workspace_path(design['settings']), workspace_path('scripts/improvement_v2_utility.py'), workspace_path('scripts/utility_support.py'), workspace_path('src/evaluation/classifier_metrics.py'), workspace_path('src/evaluation/utility_training.py')]
    checked(paths[1], design['settings_sha256'])
    receipt = OUT / 'design.json'
    if receipt.exists() or (WORK.exists() and any(WORK.iterdir())):
        raise FileExistsError("Utility protocol must precede this campaign's fits")
    atomic_json(receipt, {'utc': utc(), 'design': design, 'files': {str(workspace_relative(p)): sha256(p) for p in paths}, 'development_target_hashes': {k: sha256(workspace_path(p)) for (k, p) in design['development_targets'].items() if k == '30'}, 'test_features_read': False})

def config():
    doc = read(OUT / 'design.json')
    for (rel, sig) in doc['files'].items():
        checked(workspace_path(rel), sig)
    return doc['design']

def paths(cap):
    return (OUT / f'cap{cap}', WORK / f'cap{cap}')

def tasks(cfg):
    methods = cfg['controls'] + cfg['candidates']
    sources = [('TRTR', 0)] + [(m, g) for g in cfg['generator_seeds'] for m in methods]
    return [(m, g, a, s) for (m, g) in sources for s in cfg['classifier_seeds'] for a in cfg['architectures']]

def key(task):
    (m, g, a, s) = task
    return f'g{g}_{m}_{a}_c{s}'

def source(cfg, cap, t):
    (m, g, _, _) = t
    path = cfg['real_source'] if m == 'TRTR' else cfg['source_path']
    return workspace_path(path.format(cap=cap, generator=g, method=m))

def split(pool, cap, cfg):
    (x, m, y, ids) = [pool[name] for name in FIELDS]
    (nfit, nmon) = (cfg[name] for name in ('train_per_class', 'monitor_per_class'))
    if x.shape != (len(y), cap, 3) or m.shape != x.shape[:2] or len(np.unique(ids)) != len(y):
        raise ValueError('Malformed sample tensor, IDs or masks')
    if not np.all((m == 0) | (m == 1)) or not np.array_equal(np.bincount(y, minlength=5), np.full(5, nfit + nmon)):
        raise ValueError('Changed mask or class attempt budget')
    groups = np.stack([np.flatnonzero(y == i) for i in range(5)])
    return [util.subset({**pool, 'mask': m.astype(bool), 'labels': y.astype(np.int64)}, ix.ravel()) for ix in (groups[:, :nfit], groups[:, nfit:])]

def invalid_counts(data):
    mask = data['mask']
    x = data['x']
    badpt = np.any(mask & (x[:, :, 2] < 0), axis=1)
    badfinite = np.any(mask & ~np.isfinite(x).all(axis=2), axis=1)
    empty = ~mask.any(axis=1)
    bad = badpt | badfinite | empty
    return {'n': int(len(mask)), 'invalid': int(bad.sum()), 'negative_pt': int(badpt.sum()), 'nonfinite': int(badfinite.sum()), 'empty_mask': int(empty.sum()), 'invalid_by_class': np.bincount(data['labels'][bad], minlength=5).tolist()}

def fit(cfg, cap, t, device, threads):
    (out, work) = paths(cap)
    folder = work / key(t)
    folder.mkdir(parents=True, exist_ok=True)
    receipt = out / 'fits' / (key(t) + '.json')
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            return
        p = source(cfg, cap, t)
        (m, g, a, s) = t
        hardware = {'host': socket.gethostname(), 'processor': platform.machine(), 'threads': threads}
        if device == 'cuda:0':
            idx = os.environ.get('CUDA_VISIBLE_DEVICES', '')
            if not idx.isdecimal():
                raise ValueError('One physical GPU must be explicitly assigned')
            hardware.update(gpu_idle(idx))
            torch.cuda.set_device(0)
            torch.cuda.reset_peak_memory_stats()
        util.configure_torch(threads)
        p_sig = sha256(p)
        pool = read_npz(p, FIELDS)
        (train, monitor) = split(pool, cap, cfg)
        diagnostics = [invalid_counts(d) for d in (train, monitor)]
        basic = dict(source=m, generator=g, architecture=a, classifier_seed=s, device=device, hardware=hardware, data_sha256=p_sig, train_ids=util.ids_hash(train['ids']), monitor_ids=util.ids_hash(monitor['ids']), diagnostics=diagnostics, attempts=len(pool['ids']), protocol_sha256=sha256(CONFIG), utc=utc(), python=sys.version.split()[0], torch=torch.__version__)
        if any((r['invalid'] for r in diagnostics)):
            atomic_json(receipt, {**basic, 'eligible': False, 'reason': 'At least one original source jet is outside the nonnegative classifier input domain.'})
            return
        settings = read(workspace_path(cfg['settings']))['utility'][a]
        pipeline = util.train_part_pipeline if a == 'part' else util.train_omni_pipeline
        hardware['rss_before_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        (before, cpu) = (perf_counter(), process_time())
        context = dict(source_id=key(t), protocol_sha256=sha256(CONFIG), dataset_sha256=p_sig)
        (bundle, stages) = pipeline(train, monitor, settings, s, folder, context, device)
        if device == 'cuda:0':
            torch.cuda.synchronize()
        (elapsed, cpu) = (perf_counter() - before, process_time() - cpu)
        atomic_torch(folder / 'model.pt', bundle)
        atomic_json(receipt, {**basic, 'eligible': True, 'wall_seconds': elapsed, 'cpu_seconds': cpu, 'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda:0' else None, 'stages': stages, 'model_sha256': sha256(folder / 'model.pt')})

def lane(cfg, cap, device, threads, workers, seeds, watch):
    (out, work) = paths(cap)
    work.mkdir(parents=True, exist_ok=True)
    wanted = [t for t in tasks(cfg) if not seeds or t[3] in seeds]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {}
        while True:
            for future in list(running):
                if future.done():
                    future.result()
                    del running[future]
            left = [t for t in wanted if not (out / 'fits' / (key(t) + '.json')).exists()]
            available = [t for t in left if t not in running.values() and source(cfg, cap, t).exists()]
            for t in available[:workers - len(running)]:
                cmd = [sys.executable, __file__, 'fit', '--cap', str(cap), '--key', key(t), '--device', device, '--threads', str(threads)]
                print(f'{utc()} {key(t)} {device}', flush=True)
                running[pool.submit(subprocess.run, cmd, check=True)] = t
            if not running and (not left or not watch):
                return
            if running:
                wait(running, timeout=2, return_when=FIRST_COMPLETED)
            else:
                sleep(2)

def seal_analysis(cap):
    (out, _) = paths(cap)
    p = out / 'analysis_seal.json'
    if p.exists():
        return
    if (out / 'target.npz').exists():
        raise RuntimeError('Target was already opened for predictions')
    files = [Path(__file__), workspace_path('scripts/ps_gain_utility_report.py'), workspace_path('scripts/utility_support.py')]
    atomic_json(p, dict(utc=utc(), files={str(workspace_relative(p)): sha256(p) for p in files}, completed_fits=len(list((out / 'fits').glob('*.json'))), target_predictions_computed=False))

def npz_atomic(path, **arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as f:
        np.savez_compressed(f, **arr)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)

def evaluate(cfg, cap, index, workers):
    (out, work) = paths(cap)
    util.configure_torch(1)
    receipts = [read(out / 'fits' / (key(t) + '.json')) for t in tasks(cfg)]
    for (rel, sig) in read(out / 'analysis_seal.json')['files'].items():
        checked(workspace_path(rel), sig)
    models = {key(t): r.get('model_sha256') for (t, r) in zip(tasks(cfg), receipts)}
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.evaluation.lock').open('a') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not (out / 'fit_seal.json').exists():
            atomic_json(out / 'fit_seal.json', dict(utc=utc(), models=models, config=sha256(CONFIG)))
        elif read(out / 'fit_seal.json')['models'] != models:
            raise RuntimeError('Fit seal differs')
    target = workspace_path(cfg['development_targets'][str(cap)])
    checked(target, read(OUT / 'design.json')['development_target_hashes'][str(cap)])
    original = read_npz(target, FIELDS)
    ref = util.subset(original, np.flatnonzero(physical_eligibility(original['x'], original['mask'])))
    en = np.where(ref['mask'], ref['x'][..., 2].astype(float) * np.cosh(ref['x'][..., 0].astype(float)), 0.0).sum(axis=1)
    band = np.abs(en - 1) <= 0.025
    with (out / '.evaluation.lock').open('a') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not (out / 'target.npz').exists():
            npz_atomic(out / 'target.npz', ids=ref['ids'], labels=ref['labels'], band=band)
        else:
            old = read_npz(out / 'target.npz')
            for (name, arr) in [('ids', ref['ids']), ('labels', ref['labels']), ('band', band)]:
                np.testing.assert_array_equal(old[name], arr)
    target_sha = sha256(out / 'target.npz')
    for (t, r) in list(zip(tasks(cfg), receipts))[index::workers]:
        k = key(t)
        done = out / 'metrics' / (k + '.json')
        pred = out / 'predictions' / (k + '.npz')
        if not r['eligible'] or done.exists():
            continue
        if pred.exists():
            probs = read_npz(pred)['probabilities']
        else:
            model = torch.load(checked(work / k / 'model.pt', r['model_sha256']), map_location='cpu', weights_only=True)
            (probs, _) = util.predict_new(model, ref, 'cpu')
            npz_atomic(pred, probabilities=probs)
        by_population = {name: multiclass_metrics(ref['labels'][keep], probs[keep], cfg['classes']) for (name, keep) in [('inclusive', np.ones(len(en), bool)), ('band', band)]}
        atomic_json(done, dict(metrics=by_population, model_sha256=r['model_sha256'], prediction_sha256=sha256(pred), target_sha256=target_sha))

def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('freeze', 'lane', 'fit', 'seal-analysis', 'evaluate'))
    p.add_argument('--cap', type=int, choices=(30,), default=30)
    p.add_argument('--key')
    p.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--seeds', nargs='+', type=int)
    p.add_argument('--watch', action='store_true')
    a = p.parse_args()
    if a.key:
        a.key = a.key.replace('PS-C', 'RELAX').replace('PS-A', 'PSA').replace('PS-B', 'PSB')
    if a.phase == 'freeze':
        freeze()
        return
    cfg = config()
    if a.phase == 'lane':
        lane(cfg, a.cap, a.device, a.threads, a.workers, a.seeds, a.watch)
    elif a.phase == 'fit':
        fit(cfg, a.cap, next((t for t in tasks(cfg) if key(t) == a.key)), a.device, a.threads)
    elif a.phase == 'seal-analysis':
        seal_analysis(a.cap)
    elif a.phase == 'evaluate':
        evaluate(cfg, a.cap, a.index, a.workers)
if __name__ == '__main__':
    main()
