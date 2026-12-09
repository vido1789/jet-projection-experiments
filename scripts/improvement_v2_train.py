#!/usr/bin/env python3
"""New-stage masked v-DDPM training, paired raw/EMA validation and exact resume.

The historical train.py and diffusion implementation are unchanged. This
trainer reads train.npz, validation.npz and their train-fitted normalizer only.
There is no physical penalty, test reader or sampler-dependent training loss.
Every raw/EMA comparison uses the SAME fixed validation noise and timesteps.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import shutil
import sys
from time import perf_counter, process_time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import workspace

import numpy as np
import torch

from src.models.diffusion import CosineDDPM, PointDenoiser, masked_noise_loss
from src.models.improvement_v2_diffusion import (
    EnergyPointDenoiser, fit_energy_condition_stats, masked_clean_energy,
)
from src.reproducibility import atomic_json, sha256

SOURCE_FILES = ('scripts/improvement_v2_train.py', 'src/models/diffusion.py', 'src/reproducibility.py')


class ExponentialMovingAverage:
    """Constant-decay shadow weights; raw parameters are never modified."""
    def __init__(self, model, decay):
        if not 0 < float(decay) < 1:
            raise ValueError('EMA decay must be strictly between0 and1')
        self.decay = float(decay)
        self.updates = 0
        self.model = deepcopy(model).eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        raw = model.state_dict()
        shadow = self.model.state_dict()
        parameter_names = set(dict(model.named_parameters()))
        if raw.keys() != shadow.keys():
            raise ValueError('EMA/raw state structures differ')
        for name, value in shadow.items():
            if name in parameter_names and (value.is_floating_point() or value.is_complex()):
                value.mul_(self.decay).add_(raw[name].detach(), alpha=1-self.decay)
            else:
                value.copy_(raw[name])
        self.updates += 1

    def state_dict(self):
        return {'decay': self.decay, 'updates': self.updates, 'model': self.model.state_dict()}

    def load_state_dict(self, state):
        if float(state['decay']) != self.decay or int(state['updates']) < 0:
            raise ValueError('EMA decay/update count differs')
        self.model.load_state_dict(state['model'])
        self.updates = int(state['updates'])


def atomic_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_copy(source, target):
    target = Path(target)
    temporary = target.with_suffix(target.suffix+'.tmp')
    with Path(source).open('rb') as input_stream, temporary.open('wb') as output_stream:
        shutil.copyfileobj(input_stream, output_stream)
        output_stream.flush(); os.fsync(output_stream.fileno())
    os.replace(temporary, target)


@contextmanager
def owned_run_lock(out):
    with (Path(out)/'.training.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process owns this training run') from exc
        yield


def validate_config(cfg):
    required = ('data', 'seed', 'model', 'diffusion_steps', 'steps', 'batch_size',
                'learning_rate', 'validate_every')
    if any(key not in cfg for key in required):
        raise ValueError('Missing required training configuration field')
    if cfg.get('prediction', 'v') != 'v':
        raise ValueError('This v2 trainer uses v-MSE only; do not compare unlike loss parameterizations')
    if cfg.get('physical_penalty', 0) != 0:
        raise ValueError('Physical training penalties are excluded from this comparison')
    if cfg.get('conditioning', 'none') not in ('none', 'energy', 'energy_constant'):
        raise ValueError('Conditioning must be none, energy or energy_constant')
    if any(name in cfg['model'] for name in ('energy_mean', 'energy_std')):
        raise ValueError('Energy condition statistics are fitted from train, never supplied in model config')
    for name in ('steps', 'batch_size', 'validate_every', 'diffusion_steps'):
        if int(cfg[name]) != cfg[name] or cfg[name] < (2 if name=='diffusion_steps' else 1):
            raise ValueError(f'Positive integer {name} required')
    decay = float(cfg.get('ema_decay', 0.))
    if not np.isfinite(decay) or not 0 <= decay < 1:
        raise ValueError('EMA decay must lie in[0,1)')
    selection = cfg.get('selection_weights', 'ema' if decay else 'raw')
    if selection not in ('raw', 'ema') or selection=='ema' and decay==0:
        raise ValueError('EMA selection requires an enabled EMA')
    if not np.isfinite(cfg['learning_rate']) or cfg['learning_rate'] <= 0:
        raise ValueError('Positive finite learning rate required')
    if int(cfg.get('checkpoint_every', cfg['validate_every'])) < 1:
        raise ValueError('Positive checkpoint interval required')
    if int(cfg.get('validation_noise_bins', 5)) < 1:
        raise ValueError('Positive validation noise-bin count required')
    return decay, selection


def configure_backend(cfg):
    torch.set_num_threads(int(cfg.get('threads', 1)))
    requested_interop = int(cfg.get('interop_threads', 1))
    if torch.get_num_interop_threads() != requested_interop:
        torch.set_num_interop_threads(requested_interop)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return {'torch': torch.__version__, 'numpy': np.__version__, 'python': platform.python_version(),
            'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'cuda_version': torch.version.cuda}


def load_data(cfg, device):
    directory = workspace.path(cfg['data'])
    normalizer = json.loads((directory/'normalizer.json').read_text())
    if normalizer.get('fitted_split') != 'train':
        raise ValueError('A verified train-fitted normalizer is required')
    result = {}
    class_counts = {}
    conditioned = cfg.get('conditioning', 'none') != 'none'
    clean_energies = {}
    for split in ('train', 'validation'):
        with np.load(directory/f'{split}.npz', allow_pickle=False) as source:
            x = np.asarray(source['x_standardized'], dtype=np.float32)
            mask = np.asarray(source['mask'])
            labels = np.asarray(source['labels'])
            physical = np.asarray(source['x'], dtype=np.float64) if conditioned else None
        if (x.ndim != 3 or x.shape[-1] != 3 or mask.shape != x.shape[:-1]
                or labels.shape != (len(x),) or not len(x)):
            raise ValueError('Invalid masked point-cloud dataset shapes')
        if (not np.all((mask==0)|(mask==1)) or np.any(mask.sum(-1)==0)
                or not np.all(np.isfinite(np.where(mask[..., None], x, 0.)))):
            raise ValueError('Active features must be finite and masks nonempty binary')
        if (not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0)
                or np.any(labels >= cfg['model'].get('classes', 5))):
            raise ValueError('Invalid class labels')
        result[split] = (torch.tensor(x, device=device),
                         torch.tensor(mask, dtype=torch.bool, device=device),
                         torch.tensor(labels, dtype=torch.long, device=device))
        if conditioned:
            if physical.shape != x.shape:
                raise ValueError('Clean physical and standardized cloud shapes differ')
            mean, std = np.asarray(normalizer['mean']), np.asarray(normalizer['std'])
            if (mean.shape != (3,) or std.shape != (3,) or not np.all(np.isfinite(mean))
                    or not np.all(np.isfinite(std)) or np.any(std <= 0)):
                raise ValueError('Invalid fixed train-only coordinate normalizer')
            expected = np.where(mask[..., None], (physical-mean)/std, 0.).astype(np.float32)
            if not np.allclose(x, expected, rtol=5e-7, atol=5e-7):
                raise ValueError('Clean physical energy source disagrees with standardized training coordinates')
            clean_energies[split] = masked_clean_energy(physical, mask)
        class_counts[split] = {str(k): int(np.sum(labels==k))
                               for k in range(cfg['model'].get('classes', 5))}
    hashes = {name: sha256(directory/name) for name in ('train.npz', 'validation.npz', 'normalizer.json')}
    if conditioned:
        stats = fit_energy_condition_stats(clean_energies['train'], split='train')
        result['energy_condition_stats'] = asdict(stats)
        result['energy_condition_provenance'] = {
            'train_npz_sha256': hashes['train.npz'], 'coordinate_normalizer_sha256': hashes['normalizer.json'],
            'fit_population': 'all clean training jets, one energy per authoritative masked cloud',
            'validation_fit_used': False, 'test_used': False,
            'condition': cfg['conditioning'], 'nn_condition_dtype': 'float32', 'fit_dtype': 'float64',
            'definition': stats.definition,
            'validation_condition': 'its own clean energy' if cfg['conditioning']=='energy' else 'training energy mean',
            'generation_condition': 'external target energy; never inferred from noisy state' if cfg['conditioning']=='energy' else 'training energy mean',
        }
        for split in ('train', 'validation'):
            values = (clean_energies[split] if cfg['conditioning']=='energy'
                      else np.full(len(clean_energies[split]), stats.mean, dtype=np.float64))
            result[split] += (torch.tensor(values, dtype=torch.float32, device=device),)
    return result, hashes, class_counts


def grouped_validation(losses, labels, indices, classes, diffusion_steps, bins):
    """Equal-jet means; every particle mask already entered each jet's loss."""
    losses = np.asarray(losses, dtype=np.float64)
    labels = np.asarray(labels)
    bin_ids = np.minimum(np.asarray(indices)*bins//diffusion_steps, bins-1)
    def group(selection):
        count = int(np.sum(selection))
        return {'count': count, 'mean_v_mse': float(losses[selection].mean()) if count else None}
    return {'mean_v_mse': float(losses.mean()), 'jets': len(losses),
            'by_class': {str(k): group(labels==k) for k in range(classes)},
            'by_noise_index_bin': {str(k): group(bin_ids==k) for k in range(bins)},
            'noise_index_bin_rule': 'min(floor(index*bins/diffusion_steps),bins-1)',
            'weighting': 'Each jet has equal weight; its loss averages active particles and3features.'}


@torch.no_grad()
def validate_models(model, ema, diffusion, validation_data, cfg):
    x, mask, labels = validation_data[:3]
    condition = validation_data[3] if cfg.get('conditioning', 'none') != 'none' else None
    device = x.device
    training = model.training
    model.eval()
    if ema is not None:
        ema.model.eval()
    generator = torch.Generator(device='cpu').manual_seed(int(cfg.get('validation_seed', 739201)))
    losses = {'raw': [], **({'ema': []} if ema is not None else {})}
    saved_labels, saved_indices = [], []
    start = perf_counter()
    for offset in range(0, len(x), cfg['batch_size']):
        xx, mm, ll = [tensor[offset:offset+cfg['batch_size']] for tensor in (x, mask, labels)]
        cpu_index = torch.randint(diffusion.steps, (len(xx),), generator=generator)
        cpu_noise = torch.randn(xx.shape, generator=generator, dtype=torch.float32)
        index, noise = cpu_index.to(device), cpu_noise.to(device)
        noisy = diffusion.corrupt(xx, index, noise, mm)
        target = diffusion.target(xx, noise, index, 'v')
        for name, predictor in [('raw', model)]+([('ema', ema.model)] if ema is not None else []):
            prediction = (predictor(noisy, (index+1)/diffusion.steps, mm, ll)
                          if condition is None else predictor(noisy, (index+1)/diffusion.steps, mm, ll,
                                                              condition[offset:offset+len(xx)]))
            per_jet = torch.where(mm[..., None], (prediction-target).square(), 0.).sum((1, 2))/(3*mm.sum(1))
            if not torch.all(torch.isfinite(per_jet)):
                raise FloatingPointError('Nonfinite validation loss')
            losses[name].append(per_jet.double().cpu().numpy())
        saved_labels.append(ll.cpu().numpy()); saved_indices.append(cpu_index.numpy())
    model.train(training)
    classes, bins = cfg['model'].get('classes', 5), int(cfg.get('validation_noise_bins', 5))
    return {name: grouped_validation(np.concatenate(value), np.concatenate(saved_labels),
                     np.concatenate(saved_indices), classes, diffusion.steps, bins)
            for name, value in losses.items()}, perf_counter()-start


def capture_rng(batch_generator, device):
    return {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(),
            'python': random.getstate(), 'batch': batch_generator.get_state(),
            'cuda': torch.cuda.get_rng_state_all() if device.type=='cuda' else []}


def restore_rng(state, batch_generator, device):
    torch.set_rng_state(state['torch']); np.random.set_state(state['numpy'])
    random.setstate(state['python']); batch_generator.set_state(state['batch'])
    if device.type=='cuda':
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device count changed on resume')
        torch.cuda.set_rng_state_all(state['cuda'])


def train(cfg, out, resume=False, stop_after=None):
    """Train one immutable configuration; stop_after is an absolute global step."""
    decay, selection = validate_config(cfg)
    cfg = deepcopy(cfg)
    out = Path(out)
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
        (out/'checkpoints').mkdir(); (out/'invocations').mkdir(); (out/'source_snapshot').mkdir()
    elif not out.is_dir():
        raise FileNotFoundError('Resume requires an existing owned run')
    with owned_run_lock(out):
        return _train_locked(cfg, out, resume, stop_after, decay, selection)


def _train_locked(cfg, out, resume, stop_after, decay, selection):
    invoked = perf_counter(); cpu_started = process_time()
    invocation_number = len(list((out/'invocations').glob('*.started.json')))+1
    invocation_name = f'{invocation_number:06d}'
    started = {'pid': os.getpid(), 'created_utc': datetime.now(timezone.utc).isoformat(),
               'resume': resume, 'stop_after_global_step': stop_after, 'device': cfg.get('device', 'cpu'),
               'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
               'argv': sys.argv}
    atomic_json(out/'invocations'/f'{invocation_name}.started.json', started)
    if resume and json.loads((out/'config.json').read_text()) != cfg:
        raise ValueError('Resume requires the exact original configuration')
    if not resume:
        atomic_json(out/'config.json', cfg)
    runtime = configure_backend(cfg)
    device = torch.device(cfg.get('device', 'cpu'))
    if device.type=='cuda':
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise ValueError('Deterministic CUDA workspace configuration required')
        torch.cuda.reset_peak_memory_stats(device)
    seed = int(cfg['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(seed)
    data, data_hashes, class_counts = load_data(cfg, device)
    conditioned = cfg.get('conditioning', 'none') != 'none'
    source_files = SOURCE_FILES + (('src/models/improvement_v2_diffusion.py',) if conditioned else ())
    source_hashes = {name: sha256(workspace.path(name)) for name in source_files}
    if not resume:
        for name in source_files:
            destination = out/'source_snapshot'/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(workspace.path(name), destination)
    manifest = {'schema': 'improvement_v2_v_training_v1', 'source_hashes': source_hashes,
                'data_sha256': data_hashes, 'runtime': runtime, 'class_counts': class_counts,
                'precision': 'float32', 'prediction': 'v', 'physical_penalty': 0,
                'test_used': False, 'selection_metric': 'fixed_noise_validation_v_mse',
                'selection_weights': selection, 'validation_seed': int(cfg.get('validation_seed', 739201)),
                'validation_noise_source': 'CPU generator reinitialized identically at every validation; shared between raw/EMA.',
                'ema_decay': decay, 'ema_effective_window_updates': 1/(1-decay) if decay else None,
                'resume_contract': 'Exact config/data/code/runtime, optimizer/scheduler and all stochastic states; only last.pt resumes.',
                'device_name': torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'}
    if conditioned:
        stats = data['energy_condition_stats']
        manifest['energy_condition_stats'] = stats
        manifest['energy_condition_provenance'] = data['energy_condition_provenance']
        model = EnergyPointDenoiser(**cfg['model'], energy_mean=stats['mean'], energy_std=stats['std'])
        resolved_config = {**cfg, 'energy_condition_stats': stats,
                           'energy_condition_provenance': data['energy_condition_provenance']}
        if resume and json.loads((out/'resolved_config.json').read_text()) != resolved_config:
            raise ValueError('Resume resolved clean-energy condition changed')
        atomic_json(out/'resolved_config.json', resolved_config)
    else:
        model = PointDenoiser(**cfg['model'])
        resolved_config = cfg
    manifest['conditioning'] = cfg.get('conditioning', 'none')
    manifest['ema_buffers'] = 'Copied exactly from raw model; only trainable parameters are averaged.'
    model = model.to(device=device, dtype=torch.float32)
    ema = ExponentialMovingAverage(model, decay) if decay else None
    diffusion = CosineDDPM(cfg['diffusion_steps'], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg.get('weight_decay', 0.))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg['steps'],
                    eta_min=cfg.get('minimum_learning_rate', cfg['learning_rate']/10))
    batch_generator = torch.Generator(device='cpu').manual_seed(seed+10000)
    step, best_raw, best_ema, stale = 0, math.inf, math.inf, 0
    best_raw_step = best_ema_step = None
    history, last_train_loss, last_gradient_norm = [], None, None
    elapsed_before = 0.
    if resume:
        saved_manifest = json.loads((out/'manifest.json').read_text())
        for key in ('source_hashes', 'data_sha256', 'runtime', 'selection_weights'):
            if saved_manifest[key] != manifest[key]:
                raise ValueError(f'Resume {key} changed')
        checkpoint = torch.load(out/'checkpoints/last.pt', map_location='cpu', weights_only=False)
        if checkpoint['step'] >= cfg['steps'] or checkpoint.get('terminal_training_state')=='early_stopped':
            raise ValueError('Completed training must not be relaunched')
        model.load_state_dict(checkpoint['raw_model'])
        optimizer.load_state_dict(checkpoint['optimizer']); scheduler.load_state_dict(checkpoint['scheduler'])
        if ema is not None:
            ema.load_state_dict(checkpoint['ema'])
        elif checkpoint['ema'] is not None:
            raise ValueError('Resume EMA configuration differs')
        batch_generator.set_state(checkpoint['rng']['batch'])
        restore_rng(checkpoint['rng'], batch_generator, device)
        step, best_raw, best_ema, stale = [checkpoint[key] for key in ('step', 'best_raw', 'best_ema', 'stale')]
        best_raw_step, best_ema_step = checkpoint['best_raw_step'], checkpoint['best_ema_step']
        history, elapsed_before = checkpoint['history'], checkpoint['elapsed_to_checkpoint_seconds']
        last_train_loss, last_gradient_norm = checkpoint['last_train_loss'], checkpoint['last_gradient_norm']
    manifest['parameters'] = sum(p.numel() for p in model.parameters())
    atomic_json(out/'manifest.json', manifest)
    stop = cfg['steps'] if stop_after is None else min(cfg['steps'], int(stop_after))
    if stop < step:
        raise ValueError('Controlled stop precedes the resumed global step')
    training_started = perf_counter()

    def payload(weights_kind='raw', terminal_state='running'):
        raw = model.state_dict(); ema_state = ema.state_dict() if ema is not None else None
        return {'schema': 'improvement_v2_training_checkpoint_v1',
                'model': raw if weights_kind=='raw' else ema_state['model'],
                'raw_model': raw, 'ema': ema_state, 'weights_kind': weights_kind,
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'step': step, 'best_raw': best_raw, 'best_ema': best_ema,
                'best_raw_step': best_raw_step, 'best_ema_step': best_ema_step,
                'best': best_raw if selection=='raw' else best_ema,
                'history': history, 'stale': stale, 'last_train_loss': last_train_loss,
                'last_gradient_norm': last_gradient_norm, 'config': cfg,
                'resolved_config': resolved_config,
                'rng': capture_rng(batch_generator, device),
                'elapsed_to_checkpoint_seconds': elapsed_before+perf_counter()-training_started,
                'source_hashes': source_hashes, 'data_sha256': data_hashes,
                'terminal_training_state': terminal_state,
                'ema_updates': ema.updates if ema is not None else 0}

    def validation_event():
        nonlocal best_raw, best_ema, best_raw_step, best_ema_step, stale
        validation, seconds = validate_models(model, ema, diffusion, data['validation'], cfg)
        raw_loss = validation['raw']['mean_v_mse']
        ema_loss = validation['ema']['mean_v_mse'] if ema is not None else None
        improved_raw, improved_ema = raw_loss < best_raw, ema_loss is not None and ema_loss < best_ema
        improved_selected = improved_raw if selection=='raw' else improved_ema
        if improved_raw:
            best_raw, best_raw_step = raw_loss, step
        if improved_ema:
            best_ema, best_ema_step = ema_loss, step
        stale = 0 if improved_selected else stale+1
        row = {'step': step, 'train_v_mse': last_train_loss, 'gradient_norm_before_clip': last_gradient_norm,
               'validation_v_mse_raw': raw_loss, 'validation_v_mse_ema': ema_loss,
               'validation': validation, 'validation_seconds': seconds,
               'learning_rate': scheduler.get_last_lr()[0],
               'ema_updates': ema.updates if ema is not None else 0,
               'initial_weight_remaining_in_ema': decay**ema.updates if ema is not None else None,
               'elapsed_seconds': elapsed_before+perf_counter()-training_started}
        history.append(row)
        if improved_raw:
            atomic_checkpoint(out/'checkpoints/best_raw.pt', payload('raw'))
        if improved_ema:
            atomic_checkpoint(out/'checkpoints/best_ema.pt', payload('ema'))
        if improved_selected:
            atomic_copy(out/f'checkpoints/best_{selection}.pt', out/'checkpoints/best.pt')
        atomic_json(out/'history.json', history)
        print(json.dumps({key: value for key, value in row.items() if key!='validation'}, allow_nan=False), flush=True)

    if step==0 and not history:
        validation_event()
        atomic_checkpoint(out/'checkpoints/last.pt', payload())
    x, mask, labels = data['train'][:3]
    condition = data['train'][3] if conditioned else None
    model.train()
    early_stopped = False
    checkpoint_every = int(cfg.get('checkpoint_every', cfg['validate_every']))
    while step < stop:
        indices = torch.randint(len(x), (cfg['batch_size'],), generator=batch_generator).to(device)
        xx, mm, ll = x[indices], mask[indices], labels[indices]
        index = torch.randint(diffusion.steps, (len(xx),), device=device)
        noise = torch.randn(xx.shape, device=device, dtype=torch.float32)
        noisy = diffusion.corrupt(xx, index, noise, mm)
        target = diffusion.target(xx, noise, index, 'v')
        prediction = (model(noisy, (index+1)/diffusion.steps, mm, ll) if condition is None else
                      model(noisy, (index+1)/diffusion.steps, mm, ll, condition[indices]))
        loss = masked_noise_loss(prediction, target, mm)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite v-MSE; last valid checkpoint preserved')
        optimizer.zero_grad(set_to_none=True); loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('gradient_clip', 1.), error_if_nonfinite=True)
        optimizer.step(); scheduler.step()
        if ema is not None:
            ema.update(model)
        step += 1
        last_train_loss, last_gradient_norm = float(loss.item()), float(norm)
        if step % cfg['validate_every']==0 or step==cfg['steps']:
            validation_event()
            early_stopped = stale >= cfg.get('patience', 1000000)
        if step % checkpoint_every==0 or step==stop or early_stopped:
            atomic_checkpoint(out/'checkpoints/last.pt', payload(terminal_state='early_stopped' if early_stopped else 'running'))
        if early_stopped:
            break
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    status = 'early_stopped' if early_stopped else 'finished' if step==cfg['steps'] else 'interrupted'
    if any(sha256(workspace.path(name)) != source_hashes[name] for name in source_files):
        raise ValueError('Training source changed during execution; preserve source snapshot and run')
    elapsed = perf_counter()-invoked
    receipt = {**started, 'status': status, 'step': step, 'wall_seconds': elapsed,
               'process_cpu_seconds': process_time()-cpu_started,
               'process_peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
               'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,
               'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0}
    atomic_json(out/'invocations'/f'{invocation_name}.finished.json', receipt)
    recorded_wall = sum(json.loads(p.read_text())['wall_seconds'] for p in (out/'invocations').glob('*.finished.json'))
    summary = {**receipt, 'best_validation_loss': best_raw if selection=='raw' else best_ema,
               'best_validation_loss_raw': best_raw, 'best_validation_loss_ema': best_ema if ema is not None else None,
               'best_raw_step': best_raw_step, 'best_ema_step': best_ema_step,
               'selection_weights': selection, 'ema_decay': decay,
               'ema_updates': ema.updates if ema is not None else 0,
               'total_recorded_invocation_wall_seconds': recorded_wall,
               'unfinished_invocation_count': len(list((out/'invocations').glob('*.started.json')))-len(list((out/'invocations').glob('*.finished.json'))),
               'checkpoint_sha256': sha256(out/'checkpoints/best.pt'),
               'last_checkpoint_sha256': sha256(out/'checkpoints/last.pt'), 'test_used': False,
               'checkpoints_sha256': {p.name: sha256(p) for p in (out/'checkpoints').glob('*.pt')}}
    atomic_json(out/'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    result = train(json.loads(args.config.read_text()), args.out, args.resume, args.stop_after)
    print(json.dumps({key: result[key] for key in ('status', 'step', 'best_validation_loss', 'wall_seconds')}), flush=True)
