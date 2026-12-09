"""Training, atomic resume and prediction kernels used by the article's classifiers."""
from __future__ import annotations
import copy
import hashlib
from pathlib import Path
import time
import numpy as np
import torch
from src.data.transforms import MaskedStandardizer
from src.evaluation.omnijet import (JetNetTokenizer, OmniJetBackbone, TokenFeatures,
    sort_particles, token_sequences)
from src.evaluation.part import make_part, part_inputs
from src.reproducibility import atomic_json

def weights_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)

def input_diagnostics(data, require_positive=False, enforce=True):
    x, mask, labels = (np.asarray(data[key]) for key in ('x', 'mask', 'labels'))
    if x.ndim != 3 or x.shape[-1] != 3 or mask.shape != x.shape[:2] or labels.shape != (len(x),):
        raise ValueError('Unaligned x/mask/labels')
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError('Nonbinary authoritative mask')
    mask = mask.astype(bool)
    bad = ~np.isfinite(x).all(-1) & mask
    nonpositive = (x[..., 2] <= 0) & mask
    result = {'jets': len(x), 'active_particles': int(mask.sum()),
              'negative_pt_particles': int(((x[..., 2] < 0) & mask).sum()),
              'zero_pt_particles': int(((x[..., 2] == 0) & mask).sum()),
              'nonpositive_pt_particles': int(nonpositive.sum()),
              'jets_with_nonpositive_pt': int(nonpositive.any(1).sum()),
              'nonfinite_active_particles': int(bad.sum()),
              'empty_jets': int((~mask.any(1)).sum()), 'dropped_jets': 0}
    if enforce and (result['nonfinite_active_particles'] or result['empty_jets']):
        raise ValueError('Nonfinite active input or empty jet; no repair')
    if enforce and require_positive and result['nonpositive_pt_particles']:
        raise ValueError('OmniJet log domain requires every selected active pT>0; no repair or exclusion')
    return result

def _rng_seed(seed):
    torch.manual_seed(seed)

def fit_epochs(model, optimizer, loss_for_rows, n, epochs, batch_size, seed,
               out, stage, gradient_clip=5., resource_guard=None, resume_context=None):
    """Atomic epoch-boundary resume, including optimizer and both torch RNGs.

    A process interrupted inside an epoch resumes its last completed boundary;
    it repeats the interrupted epoch with the identical saved RNG and weights.
    Scientific input/numeric failures are handled by the driver, never retried.
    """
    out = Path(out)
    checkpoint = out / f'resume_{stage}.pt'
    is_cuda = next(model.parameters()).is_cuda
    generator = torch.Generator().manual_seed(seed + 1)
    _rng_seed(seed)
    history, initial_epoch, elapsed = [], 0, 0.
    contract = {'batch_size': batch_size, 'gradient_clip': gradient_clip,
                'optimizer': type(optimizer).__name__, 'optimizer_defaults': optimizer.defaults,
                'source_context': resume_context}
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if (saved['stage'] != stage or saved['seed'] != seed or saved['epochs'] != epochs or saved['n'] != n or
                saved.get('contract') != contract):
            raise PermissionError('Resume contract differs from fixed training stage')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        if saved['cuda_rng'] is not None and is_cuda:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        generator.set_state(saved['shuffle_rng'])
        history, initial_epoch, elapsed = saved['history'], saved['epoch'], saved['elapsed_seconds']
    else:
        # Save a boundary even before epoch one for reproducible interruption.
        atomic_torch(checkpoint, {'stage': stage, 'seed': seed, 'epochs': epochs, 'n': n,
            'epoch': 0, 'contract': contract, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if is_cuda else None,
            'shuffle_rng': generator.get_state(), 'history': history, 'elapsed_seconds': 0.})
    for epoch in range(initial_epoch, epochs):
        started = time.perf_counter()
        model.train()
        total = 0.
        for rows in torch.randperm(n, generator=generator).split(batch_size):
            if resource_guard is not None:
                resource_guard()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_rows(rows)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite {stage} training loss')
            loss.backward()
            try:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
            except RuntimeError as error:
                raise FloatingPointError(f'Nonfinite {stage} gradient norm') from error
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        if next(model.parameters()).is_cuda:
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - started
        history.append(total / n)
        if resource_guard is not None:
            resource_guard(force=True)
        atomic_torch(checkpoint, {'stage': stage, 'seed': seed, 'epochs': epochs, 'n': n,
            'epoch': epoch + 1, 'contract': contract, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if is_cuda else None,
            'shuffle_rng': generator.get_state(), 'history': history, 'elapsed_seconds': elapsed})
        atomic_json(out / f'history_{stage}.json', {'stage': stage, 'loss_per_epoch': history,
                                                  'epochs_completed': epoch + 1, 'seconds': elapsed})
    return {'training_loss_per_epoch': history, 'seconds': elapsed, 'final_epoch': epochs,
            'resume_boundary': 'atomic completed epoch; model/optimizer/shuffle/torch RNG retained'}

def _prepare_tokens(data, normalizer, tokenizer, batch_size):
    # Validate before log; masked padding never enters the fit or the codebook.
    input_diagnostics(data, require_positive=True)
    x, mask = sort_particles(data['x'], data['mask'])
    features = torch.from_numpy(normalizer.transform(x, mask))
    valid = torch.from_numpy(mask)
    codes = []
    tokenizer.eval()
    before = weights_hash(tokenizer)
    with torch.no_grad():
        for rows in torch.arange(len(x)).split(batch_size):
            _, _, code = tokenizer(features[rows], valid[rows])
            codes.append(code)
    if weights_hash(tokenizer) != before:
        raise RuntimeError('Tokenizer changed during evaluation-only tokenization')
    return token_sequences(torch.cat(codes), valid, tokenizer.num_codes)

@torch.no_grad()
def tokenizer_components(tokenizer, features, mask, batch_size, alpha):
    tokenizer.eval()
    reconstruction_sum = vq_sum = particles = 0
    for rows in torch.arange(len(features)).split(batch_size):
        reconstructed, vq, _ = tokenizer(features[rows], mask[rows])
        if not torch.isfinite(reconstructed[mask[rows]]).all() or not torch.isfinite(vq).all():
            raise FloatingPointError('Nonfinite tokenizer objective component; no model substitution')
        n = int(mask[rows].sum())
        reconstruction_sum += float((reconstructed[mask[rows]] - features[rows][mask[rows]]).square().mean()) * n
        vq_sum += float(vq) * n
        particles += n
    reconstruction, vq = reconstruction_sum / particles, vq_sum / particles
    if not np.isfinite([reconstruction, vq, alpha * vq, reconstruction + alpha * vq]).all():
        raise FloatingPointError('Nonfinite tokenizer objective component; no model substitution')
    return {'reconstruction_mse': reconstruction, 'vq_unweighted': vq,
            'vq_weighted': alpha * vq, 'total': reconstruction + alpha * vq,
            'active_particles': particles, 'scope': 'selected source train only'}

def _fresh_head(backbone_config, num_classes, seed):
    _rng_seed(seed)
    return copy.deepcopy(OmniJetBackbone(backbone_config, num_classes).classifier)

@torch.no_grad()
def predict_final(bundle, data, device='cpu'):
    """Prediction only; never fits normalization, weights or thresholds."""
    diagnostics = input_diagnostics(data, require_positive=bundle['kind'] != 'part')
    batch_size = bundle['batch_size']
    if bundle['kind'] == 'part':
        model, _ = make_part(bundle['profile'], bundle['num_classes'])
        model.load_state_dict(bundle['state_dict'])
        model.eval().to(device)
        normalizer = MaskedStandardizer.from_dict(bundle['normalizer'])
        # Reserved reference must be physically valid, not the signed-U extension.
        features, _ = part_inputs(data['x'], data['mask'], normalizer, 'error')
        probabilities = []
        for rows in torch.arange(len(data['labels'])).split(batch_size):
            f, v, m = [value[rows].to(device) for value in features]
            probabilities.append(model(f, v=v, mask=m).softmax(-1).cpu())
    else:
        tokenizer = JetNetTokenizer(bundle['tokenizer_config'])
        tokenizer.load_state_dict(bundle['tokenizer_state'])
        tokenizer.eval().requires_grad_(False)
        model = OmniJetBackbone(bundle['backbone_config'], bundle['num_classes'])
        model.load_state_dict(bundle['model_state'])
        model.eval().requires_grad_(False)
        normalizer = TokenFeatures(bundle['normalizer']['mean'], bundle['normalizer']['scale'])
        tokens, mask = _prepare_tokens(data, normalizer, tokenizer, batch_size)
        probabilities = [model.classify(tokens[rows], mask[rows]).softmax(-1).cpu()
                         for rows in torch.arange(len(tokens)).split(batch_size)]
    return torch.cat(probabilities).numpy(), diagnostics
