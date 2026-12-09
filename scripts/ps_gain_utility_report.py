"""Verify sources and frozen probabilities and calculate the crossed development AUC family."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.workspace import path as workspace_path, relative as workspace_relative
import numpy as np
from scripts import ps_gain_utility as u
from scripts.utility_support import auc_influence, paired_draws, write_csv
from src.reproducibility import atomic_json, sha256

def verify_sources(cfg, cap):
    hashes = {}
    for g in cfg['generator_seeds']:
        previous = None
        for m in cfg['controls'] + cfg['candidates']:
            path = u.source(cfg, cap, (m, g, '', 0))
            raw = u.read_npz(path, ('ids', 'labels', 'mask'))
            if previous is None:
                previous = raw
            else:
                for k in raw:
                    np.testing.assert_array_equal(raw[k], previous[k])
            hashes[m, g] = sha256(path)
    hashes['TRTR', 0] = sha256(u.source(cfg, cap, ('TRTR', 0, '', 0)))
    return hashes

def verified_data(cfg, cap):
    (out, _) = u.paths(cap)
    target = u.read_npz(out / 'target.npz')
    target_sig = sha256(out / 'target.npz')
    receipts = {}
    probabilities = {}
    cells = []
    costs = []
    hashes = verify_sources(cfg, cap)
    sel = {'band': target['band'], 'inclusive': np.ones(len(target['ids']), dtype=bool)}
    for t in u.tasks(cfg):
        (m, g, a, s) = t
        k = u.key(t)
        r = u.read(out / 'fits' / (k + '.json'))
        receipts[t] = r
        if r['data_sha256'] != hashes[m, g]:
            raise ValueError('Training source changed for ' + k)
        costs.append(dict(source=m, generator=g, architecture=a, classifier_seed=s, device=r['device'], eligible=r['eligible'], original_rows=r['attempts'], invalid_source_rows=sum((x['invalid'] for x in r['diagnostics'])), seconds=r.get('wall_seconds'), cpu_seconds=r.get('cpu_seconds'), baseline_rss_bytes=r.get('hardware', {}).get('rss_before_bytes'), peak_rss_bytes=r.get('process_peak_rss_bytes'), peak_cuda_bytes=r.get('cuda_peak_allocated_bytes')))
        if not r['eligible']:
            continue
        summary = u.read(out / 'metrics' / (k + '.json'))
        if summary['model_sha256'] != r['model_sha256'] or summary['target_sha256'] != target_sig:
            raise ValueError('Model or evaluation target changed for ' + k)
        p = u.read_npz(u.checked(out / 'predictions' / (k + '.npz'), summary['prediction_sha256']))['probabilities']
        probabilities[t] = p
        for (group, mask) in sel.items():
            rec = summary['metrics'][group]
            (auc, _) = auc_influence(target['labels'][mask], p[mask])
            if abs(auc - rec['auc_ovr_macro']) > 1e-12:
                raise ValueError('Independent AUC mismatch ' + k)
            cells.append(dict(population=group, source=m, generator=g, architecture=a, classifier_seed=s, reference_count=int(mask.sum()), auc=auc, balanced_accuracy=rec['balanced_accuracy'], log_loss=rec['cross_entropy_nats'], brier=rec['brier_multiclass_sum'], calibration=rec['ece_10_equal_width_bins']))
    return (target, sel, probabilities, receipts, cells, costs)

def contrast_inputs(cfg, candidate, select, target, probs):
    (gs, cs) = (cfg['generator_seeds'], cfg['classifier_seeds'])
    arms = [(a, m) for a in cfg['architectures'] for m in cfg['controls'] if all(((c, g, a, s) in probs for g in gs for s in cs for c in (m, candidate)))]
    y = target['labels'][select]
    values = np.zeros((len(gs), len(cs), len(arms)))
    influence = np.zeros((*values.shape, len(y)))
    for (i, g) in enumerate(gs):
        for (j, s) in enumerate(cs):
            points = {(m, a): auc_influence(y, probs[m, g, a, s][select]) for (m, a) in {(method, a) for (a, c) in arms for method in (candidate, c)}}
            for (h, (a, m)) in enumerate(arms):
                values[i, j, h] = points[candidate, a][0] - points[m, a][0]
                influence[i, j, h] = points[candidate, a][1] - points[m, a][1]
    return (arms, values, influence)

def report(cap):
    cfg = u.config()
    (out, _) = u.paths(cap)
    (target, sel, probs, receipts, cells, costs) = verified_data(cfg, cap)
    scheduled = len(cfg['candidates']) * len(cfg['controls']) * len(cfg['architectures'])
    alpha = 0.05 / scheduled
    means = []
    for pop in sel:
        for m in ['TRTR'] + cfg['controls'] + cfg['candidates']:
            for a in cfg['architectures']:
                pool = [r for r in cells if (r['population'], r['source'], r['architecture']) == (pop, m, a)]
                row = dict(population=pop, source=m, architecture=a, eligible_fits=len(pool), scheduled_fits=len(cfg['classifier_seeds']) * (1 if m == 'TRTR' else len(cfg['generator_seeds'])))
                for field in ['auc', 'balanced_accuracy', 'log_loss', 'brier', 'calibration']:
                    row[field] = np.mean([r[field] for r in pool]) if pool else None
                means.append(row)
    rows = []
    archive = {}
    for (i, candidate) in enumerate(cfg['candidates']):
        for (pop, select) in sel.items():
            (arms, values, h) = contrast_inputs(cfg, candidate, select, target, probs)
            if arms:
                (draws, fixed) = paired_draws(values, h, cfg['bootstrap_replicates'], cfg['bootstrap_seed'] + int(pop == 'inclusive'))
                archive[candidate + '_' + pop + '_crossed'] = draws
                archive[candidate + '_' + pop + '_rows_only'] = fixed
            for a in cfg['architectures']:
                for m in cfg['controls']:
                    row = dict(population=pop, candidate=candidate, architecture=a, control=m, estimable=(a, m) in arms, difference=None, ci95_lo=None, ci95_hi=None, simultaneous_lower=None, row_only_lo=None, row_only_hi=None, noninferior=None)
                    if row['estimable']:
                        k = arms.index((a, m))
                        interval = np.quantile(draws[:, k], [0.025, 0.975])
                        fixed_interval = np.quantile(fixed[:, k], [0.025, 0.975])
                        lower = np.quantile(draws[:, k], alpha) if pop == 'band' else None
                        row.update(difference=values[:, :, k].mean(), ci95_lo=interval[0], ci95_hi=interval[1], simultaneous_lower=lower, row_only_lo=fixed_interval[0], row_only_hi=fixed_interval[1], noninferior=bool(lower > -cfg['ni_margin']) if pop == 'band' else None)
                    rows.append(row)
    for (filename, data) in [('cells.csv', cells), ('means.csv', means), ('contrasts.csv', rows), ('costs.csv', costs)]:
        write_csv(out / filename, data)
    np.savez_compressed(out / 'draws.npz', **archive)
    gates = {}
    for c in cfg['candidates']:
        band = [r for r in rows if r['population'] == 'band' and r['candidate'] == c]
        gates[c] = dict(strict_all_estimable=all((r['estimable'] for r in band)), strict_pass=all((r['noninferior'] is True for r in band)), operational_pass=all((r['noninferior'] is True for r in band if r['control'] != 'U')), ineligible_controls=sorted({r['control'] for r in band if not r['estimable']}), lowest_estimable_bound=min((r['simultaneous_lower'] for r in band if r['estimable']), default=None))
    failed = Counter((r['source'] for r in receipts.values() if not r['eligible']))
    audit = dict(protocol=sha256(u.CONFIG), scheduled_fits=len(receipts), eligible_fits=len(probs), ineligible_by_source=dict(failed), training_generator_levels=cfg['generator_seeds'], classifier_levels=cfg['classifier_seeds'], reference_rows={k: int(z.sum()) for (k, z) in sel.items()}, gates=gates, bonferroni_family=scheduled, paired_sources_verified=True, auc_rechecked_by_independent_ranks=True, new_reserved_rows_accessed=False, outputs={x: sha256(out / x) for x in ['cells.csv', 'means.csv', 'contrasts.csv', 'costs.csv', 'draws.npz']})
    atomic_json(out / 'audit.json', audit)
    return audit
if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cap', type=int, default=30, choices=(30,))
    report(parser.parse_args().cap)
