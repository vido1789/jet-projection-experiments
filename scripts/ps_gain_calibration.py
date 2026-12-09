"""Train-only noise- and energy-dependent variances for weighted projection."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import workspace

from src.constraints.weighted_energy_simplex import ENERGY_BIN_BOUNDS
from src.data.transforms import MaskedStandardizer
from src.models.diffusion import CosineDDPM, PointDenoiser
from src.reproducibility import atomic_json, sha256

OUT = workspace.path('results/ps_gain_20261123/calibration')
WORK = workspace.path('runs/ps_gain_20261123')
DESIGN_SEED = 613827
SEEDS = [241201, 241202, 241203]


def read_json(path):
    return json.loads(path.read_text())


def collect_coordinates(directory, cap):
    splits = {}
    used = set()
    for key in ('train', 'validation'):
        with np.load(directory/(key+'.npz'), allow_pickle=False) as array:
            used.update(array['ids'].tolist())
    for stage, key in enumerate(('calibration', 'calibration_audit')):
        with np.load(directory/(key+'.npz'), allow_pickle=False) as source:
            x, m, y, ids = [source[name] for name in ('x', 'mask', 'labels', 'ids')]
            if x.shape[1:] != (cap, 3) or len(set(ids.tolist())) != len(ids) or used.intersection(ids.tolist()):
                raise ValueError('Shape mismatch or overlap in calibration row IDs')
            used.update(ids.tolist())
            amount = np.where(m, x[..., 2].astype(float)*np.cosh(x[..., 0].astype(float)), 0)
            band = abs(amount.sum(1)-1) <= 0.025
            rows = []
            for cl in range(5):
                rng = np.random.default_rng(np.random.SeedSequence([DESIGN_SEED, cap, stage, cl]))
                rows.extend(rng.permutation(np.flatnonzero(band & (y == cl)))[:384])
            rows = np.asarray(rows)
            if len(np.unique(y[rows])) != 5:
                raise ValueError('Finite-band calibration split has missing classes')
            splits[key] = dict(clean=source['x_standardized'][rows], mask=m[rows].astype(bool),
                               labels=y[rows].astype(np.int64), ids=ids[rows])
    return splits


@torch.inference_mode()
def collect_errors(model, diffusion, source, scale, cap, seed, split_number):
    """Save cell-level residuals for closed-form variance and per-cell checks."""
    buffers = {(cl, q, k): [] for cl in range(5) for q in range(4) for k in range(5)}
    clean = torch.as_tensor(source['clean'], dtype=torch.float32)
    masks = torch.as_tensor(source['mask'], dtype=torch.bool)
    labels = torch.as_tensor(source['labels'], dtype=torch.int64)
    edges = clean.new_tensor(ENERGY_BIN_BOUNDS)
    for quarter in range(4):
        lo = 75 - 25*quarter
        for repeat in range(2):
            rng = np.random.default_rng(np.random.SeedSequence([DESIGN_SEED, cap, seed, split_number, quarter, repeat]))
            indices = torch.from_numpy(rng.integers(lo, lo+25, size=len(clean), dtype=np.int64))
            for begin in range(0, len(clean), 64):
                take = slice(begin, begin+64)
                x, mask, cl, ix = clean[take], masks[take], labels[take], indices[take]
                noise = torch.from_numpy(rng.standard_normal(x.shape, dtype=np.float32))
                noisy = diffusion.corrupt(x, ix, noise, mask)
                v = model(noisy, (ix.float()+1)/100, mask, cl+5)
                atten = diffusion.abar[ix, None]
                raw_error = scale*(atten.sqrt()*noisy[...,2] - (1-atten).sqrt()*v[...,2] - x[...,2]).double()
                if not bool(torch.isfinite(raw_error[mask]).all()):
                    raise ValueError('Nonfinite clean-estimation residual')
                category = torch.bucketize(noisy[..., 2].contiguous(), edges)
                flat_codes = ((5*cl[:, None] + category)[mask]).numpy()
                error = raw_error[mask].numpy()
                for c in np.unique(flat_codes):
                    buffers[int(c)//5, quarter, int(c)%5].append(error[flat_codes == c])
    return {key:np.concatenate(parts) if parts else np.empty(0) for key, parts in buffers.items()}


def fit_table(errors):
    means, variances = np.empty((2,5,4,5))
    pooled = np.empty((5,4))
    for cl in range(5):
        for q in range(4):
            all_values = np.concatenate([errors[cl, q, k] for k in range(5)])
            if not len(all_values):
                raise ValueError('No observations in pooled class/quarter')
            mean, second = all_values.mean(), np.mean(all_values**2)
            pooled[cl,q] = max(second - mean**2, 1e-14)
            for k in range(5):
                local = errors[cl, q, k]
                denom = len(local) + 128
                centered_mean = (local.sum() + 128*mean) / denom
                centered_var = (local @ local + 128*second)/denom - centered_mean**2
                means[cl,q,k] = centered_mean
                variances[cl,q,k] = max(1e-14, np.clip(centered_var, 0.05*pooled[cl,q], 20*pooled[cl,q]))
    return means, variances, pooled


def audit_table(train, audit, means, variances, pooled):
    rows = []
    accum = np.zeros((4, 6), dtype=float)
    for (cl,q,k), errors in audit.items():
        v = variances[cl,q,k]
        row = dict(cl=cl, quarter=q, bin=k, calibration_particles=len(train[cl,q,k]),
                   audit_particles=len(errors), predicted_mean=means[cl,q,k],
                   predicted_var=v, pooled_var=pooled[cl,q])
        if len(errors):
            sq = (errors - means[cl,q,k])**2
            nll = 0.5*(np.log(2*np.pi*v) + sq/v)
            nll0 = 0.5*(np.log(2*np.pi*pooled[cl,q]) + sq/pooled[cl,q])
            within = sq <= (1.96**2)*v
            row.update(audit_mean=float(errors.mean()), empirical_squared_error=float(sq.mean()),
                       standardized_squared_error=float(sq.mean()/v), mean_nll_change=float((nll-nll0).mean()),
                       interval_coverage=float(within.mean()))
            accum[q] += [len(sq), nll.sum(), nll0.sum(), sq.sum()/v, within.sum(), sq.sum()/pooled[cl,q]]
        rows.append(row)
    def summarize(s):
        n, nll, nll0, ratio, cover, ratio0 = s
        return dict(constituent_corruptions=int(n), mean_nll=nll/n, mean_baseline_nll=nll0/n,
                    weighted_minus_pooled_nll=(nll-nll0)/n, standardized_squared_error=ratio/n,
                    pooled_standardized_squared_error=ratio0/n, nominal95_coverage=cover/n)
    return rows, dict(overall=summarize(accum.sum(axis=0)), by_quarter=[summarize(s) for s in accum])


def calibrate(cap, seed, threads):
    if not 1 <= threads <= 6:
        raise ValueError('Choose between one and six CPU threads')
    before = perf_counter()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    base = WORK/f'cap{cap}'
    coords = base/'coordinates'
    run = base/f'g{seed}'
    checkpoint = run/'fit/checkpoints/best.pt'
    cfg = read_json(run/'settings.json')
    summary = read_json(run/'fit/summary.json')
    if summary['status'] != 'finished' or sha256(checkpoint) != summary['checkpoint_sha256']:
        raise ValueError('Unsealed weights')
    if cfg['seed'] != seed or cfg['model']['classes'] != 10 or cfg['prediction'] != 'v' or cfg['diffusion_steps'] != 100:
        raise ValueError('Unrecognized model/label or diffusion contract')
    release = OUT/f'cap{cap}/g{seed}'
    pinned = {'checkpoint':sha256(checkpoint), 'code':sha256(Path(__file__)), 'protocol':sha256(OUT/'protocol.json'),
              'operator':sha256(workspace.path('src/constraints/weighted_energy_simplex.py'))}
    for file in ('normalizer.json','calibration.npz','calibration_audit.npz','train.npz','validation.npz'):
        pinned[file] = sha256(coords/file)
    if (release/'variance.json').exists():
        prior = read_json(release/'variance.json')
        if prior['sha256'] != pinned:
            raise FileExistsError('Existing release was made with different inputs')
        return
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['weights_kind'] != 'ema' or state['data_sha256']['normalizer.json'] != pinned['normalizer.json']:
        raise ValueError('Unexpected checkpoint normalization or weight kind')
    norm = MaskedStandardizer.from_dict(read_json(coords/'normalizer.json'))
    diffusion = CosineDDPM(100, device='cpu')
    model = PointDenoiser(**cfg['model']).eval()
    model.load_state_dict(state['model'])
    splits = collect_coordinates(coords, cap)
    errors = {key:collect_errors(model, diffusion, arr, norm.std[2], cap, seed, n)
              for n, (key,arr) in enumerate(splits.items())}
    mean, variance, pooled = fit_table(errors['calibration'])
    rows, diagnostics = audit_table(errors['calibration'], errors['calibration_audit'], mean, variance, pooled)
    release.mkdir(exist_ok=True, parents=True)
    with (release/'audit_cells.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    audits = {name:dict(unique_rows=len(arr['ids']), by_class=np.bincount(arr['labels'],minlength=5).tolist(),
                        energy_condition='abs(retained energy - 1) <= 0.025')
              for name,arr in splits.items()}
    np.savez_compressed(release/'row_ids.npz', **{name:arr['ids'] for name,arr in splits.items()})
    atomic_json(release/'audit.json', dict(**diagnostics, populations=audits, cpu_threads=threads,
                                          wall_seconds=perf_counter()-before, test_features_read=False,
                                          sampler_domain='Training: noisy forward-corruption marginal; application: projected proposal states at nominal forward index, including off-marginal feedback and the terminal step approximated by index zero.'))
    atomic_json(release/'variance.json', dict(variance=variance.tolist(), conditional_mean_error=mean.tolist(),
                                             pooled_variance=pooled.tolist(), bin_upper_bounds=ENERGY_BIN_BOUNDS,
                                             cap=cap, seed=seed, sha256=pinned))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cap', type=int, choices=(30,), required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--threads', type=int, default=3)
    options = parser.parse_args()
    calibrate(options.cap, options.seed, options.threads)
