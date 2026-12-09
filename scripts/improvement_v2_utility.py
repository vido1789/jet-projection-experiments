"""Source-fitted ParT and OmniJet classifier kernels used in the article.

All transforms and weights use the assigned training source. Source monitoring
selects the same checkpoints as in the original experiments. This module exposes
functions only and does not open an experimental data file on import.
"""
from __future__ import annotations
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from scripts.workspace import CODE_ROOT as ROOT, path as workspace_path, relative as workspace_relative
from src.data.jetnet import ids_hash
from src.data.transforms import MaskedStandardizer
from src.evaluation.omnijet import JetNetTokenizer, OmniJetBackbone, token_sequences
from src.evaluation.part import make_part, part_inputs
from src.evaluation.utility_training import (atomic_torch, fit_epochs, input_diagnostics,
    predict_final, tokenizer_components, weights_hash)
from src.reproducibility import atomic_json, sha256

def path_string(path):
    return str(workspace_relative(Path(path).resolve()))

PART_NEURAL_STABILIZERS = {'pair_feature_log_epsilon':1e-8,
    'rapidity_denominator_floor':1e-20,
    'physical_four_vectors_modified':False,'mask_inferred_from_pt':False,
    'implementation':'Pinned weaver pairwise_lv_fts_pp/to_ptrapphim; same constants for all sources.'}

def checked_json(path):
    return json.loads(Path(path).read_text())

def nonnegative_input(data):
    diagnostics = input_diagnostics(data, enforce=False)
    if diagnostics['empty_jets'] or diagnostics['nonfinite_active_particles'] or diagnostics['negative_pt_particles']:
        raise ValueError('Utility requires finite nonnegative active pT and nonempty authoritative masks; no repair/filter')
    return diagnostics

def sort_nonnegative(x, mask):
    x, raw_mask = np.asarray(x), np.asarray(mask)
    data = {'x': x, 'mask': raw_mask, 'labels': np.zeros(len(x), dtype=np.int64)}
    nonnegative_input(data)
    mask = raw_mask.astype(bool)
    order = np.argsort(-np.where(mask, x[..., 2], -np.inf), axis=1, kind='stable')
    sorted_mask = np.take_along_axis(mask, order, axis=1)
    physical = np.take_along_axis(x, order[..., None], axis=1).copy()
    physical[~sorted_mask] = 0.
    physical[..., 1] = np.arctan2(np.sin(physical[..., 1]), np.cos(physical[..., 1]))
    return physical, sorted_mask

class ZeroSafeTokenFeatures:
    """Assigned-train RMS log1p transform; zero is a valid active value."""
    name = 'train_rms_log1p_v1'

    def __init__(self, mean, scale, pt_scale, variance_floor=1e-8, n_active=None):
        self.mean, self.scale = np.asarray(mean, np.float64), np.asarray(scale, np.float64)
        self.pt_scale, self.variance_floor = float(pt_scale), float(variance_floor)
        self.n_active = n_active
        if (self.mean.shape != (3,) or self.scale.shape != (3,) or not np.isfinite(self.mean).all()
                or not np.isfinite(self.scale).all() or np.any(self.scale <= 0)
                or not np.isfinite(self.pt_scale) or self.pt_scale <= 0):
            raise ValueError('Finite source-train normalization with positive RMS/feature scales required')

    @staticmethod
    def raw(x, mask, pt_scale):
        x, mask = np.asarray(x), np.asarray(mask)
        if not np.isfinite(pt_scale) or pt_scale <= 0:
            raise ValueError('Positive finite source-train pT RMS required')
        nonnegative_input({'x': x, 'mask': mask, 'labels': np.zeros(len(x), dtype=np.int64)})
        mask = mask.astype(bool)
        value = np.zeros(x.shape, dtype=np.float64)
        value[..., 0][mask] = np.log1p(x[..., 2][mask]/pt_scale)
        value[..., 1][mask] = x[..., 0][mask]
        value[..., 2][mask] = np.arctan2(np.sin(x[..., 1][mask]), np.cos(x[..., 1][mask]))
        if not np.isfinite(value[mask]).all():
            raise ValueError('Nonfinite zero-safe tokenizer feature; no clipping')
        return value

    @classmethod
    def fit(cls, x, mask, variance_floor=1e-8):
        x, mask = np.asarray(x), np.asarray(mask)
        nonnegative_input({'x': x, 'mask': mask, 'labels': np.zeros(len(x), dtype=np.int64)})
        active = mask.astype(bool); pt = x[..., 2][active].astype(np.float64)
        maximum = float(pt.max())
        if maximum <= 0:
            raise ValueError('All-zero training pT has zero RMS and cannot define this adapter')
        rms = maximum*float(np.sqrt(np.mean((pt/maximum)**2)))
        values = cls.raw(x, active, rms)[active]
        return cls(values.mean(0), np.maximum(values.std(0), variance_floor), rms,
                   variance_floor, int(active.sum()))

    def transform(self, x, mask, dtype=np.float32):
        raw = self.raw(x, mask, self.pt_scale)
        value = ((raw-self.mean)/self.scale).astype(dtype)
        value[~np.asarray(mask, bool)] = 0.
        return value

    def inverse(self, value, mask):
        raw = np.asarray(value, np.float64)*self.scale+self.mean
        mask = np.asarray(mask, bool)
        physical = np.zeros(raw.shape, np.float64)
        physical[..., 0][mask] = raw[..., 1][mask]
        physical[..., 1][mask] = np.arctan2(np.sin(raw[..., 2][mask]), np.cos(raw[..., 2][mask]))
        physical[..., 2][mask] = self.pt_scale*np.expm1(raw[..., 0][mask])
        if not np.isfinite(physical[mask]).all():
            raise ValueError('Nonfinite reconstruction; no clipping')
        # Decoder outputs outside the raw log1p domain remain visible (including
        # negative reconstructed pT); inverse never silently projects them.
        return physical

    def state(self):
        return {'adapter': self.name, 'mean': self.mean.tolist(), 'scale': self.scale.tolist(),
            'pt_scale_rms_train': self.pt_scale, 'variance_floor': self.variance_floor,
            'n_active_train': self.n_active, 'fit_split': 'train',
            'feature_order': ['log1p_pt_over_train_rms', 'eta_rel', 'wrapped_phi_rel'],
            'formula': 'log1p(pt_rel/s_train), s_train=sqrt(mean(pt_active_train**2)); source-train feature standardization',
            'negative_pt_policy': 'terminal_failure_no_abs_no_clipping', 'zero_policy': 'log1p(0)=0',
            'physical_samples_or_masks_modified': False}

    @classmethod
    def from_state(cls, state):
        if state['adapter'] != cls.name or state['fit_split'] != 'train':
            raise ValueError('Wrong source-fitted zero-safe feature adapter')
        return cls(state['mean'], state['scale'], state['pt_scale_rms_train'],
                   state['variance_floor'], state['n_active_train'])

def subset(data, rows):
    return {key: np.asarray(data[key])[rows] for key in ('x', 'mask', 'labels', 'ids')}

@contextmanager
def task_lock(directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.task.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def configure_torch(threads=4):
    torch.set_num_threads(int(threads))
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')

def observed_fit(model, optimizer, loss_for_rows, score, count, epochs, batch_size,
                 seed, output, stage, context, selection='best_source_validation'):
    """Reuse original resumable epochs, observing validation without RNG/state changes."""
    if selection not in ('best_source_validation', 'fixed_final_epoch'):
        raise ValueError('Unrecognized frozen validation selection policy')
    output = Path(output)
    resume_path = output/f'resume_{stage}.pt'
    initial_epoch = torch.load(resume_path, map_location='cpu', weights_only=False)['epoch'] if resume_path.exists() else 0
    epoch = initial_epoch
    selection_path = output/f'selection_{stage}.json'
    existing = checked_json(selection_path) if selection_path.exists() else {'epochs': {}, 'best_loss': None, 'best_epoch': None}
    best_path = output/f'selected_{stage}.pt'
    def observer(force=False):
        nonlocal epoch, existing
        if not force: return
        epoch += 1
        training = model.training; model.eval()
        before_weights, before_rng = weights_hash(model), torch.get_rng_state().clone()
        is_cuda = next(model.parameters()).is_cuda
        before_cuda = torch.cuda.get_rng_state_all() if is_cuda else None
        began = perf_counter()
        with torch.no_grad(): value = score()
        if not isinstance(value, dict): value = {'loss': float(value)}
        value['loss'] = float(value['loss'])
        if not np.isfinite(value['loss']): raise FloatingPointError('Nonfinite source validation loss')
        if weights_hash(model)!=before_weights or not torch.equal(before_rng, torch.get_rng_state()):
            raise PermissionError('Validation observer changed weights or training RNG')
        if is_cuda and any(not torch.equal(a,b) for a,b in zip(before_cuda,torch.cuda.get_rng_state_all())):
            raise PermissionError('Validation observer changed CUDA training RNG')
        model.train(training)
        record = {'epoch': epoch, 'score': value, 'weights_sha256': before_weights,
                  'selection_policy': selection, 'source_context': context}
        old = existing['epochs'].get(str(epoch))
        if old is not None and old != record:
            raise PermissionError('Replayed epoch validation changed; preserve and diagnose')
        existing['epochs'][str(epoch)] = record
        chosen = (selection=='fixed_final_epoch' or existing['best_loss'] is None or
                  value['loss'] < existing['best_loss'])
        if chosen:
            existing['best_loss'], existing['best_epoch'] = value['loss'], epoch
            atomic_torch(best_path, {'model': model.state_dict(), 'epoch': epoch,
                'validation': value, 'context': context, 'weights_sha256': before_weights,
                'selection_policy': selection})
        atomic_json(selection_path, existing)
    detail = fit_epochs(model, optimizer, loss_for_rows, count, epochs, batch_size, seed,
                         output, stage, gradient_clip=5., resource_guard=observer,
                         resume_context={**context, 'validation_selection': selection})
    if not best_path.exists(): raise PermissionError('Completed stage lacks a selected trained checkpoint')
    selected = torch.load(best_path, map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model'])
    return {**detail, 'selected_epoch': selected['epoch'], 'selection_policy': selection,
            'selected_source_validation_loss': selected['validation']['loss'],
            'selected_checkpoint': path_string(best_path), 'selected_checkpoint_sha256': sha256(best_path)}

def tensor_batches(model, inputs, labels, batch_size, classification=True):
    device = next(model.parameters()).device
    total, denominator = 0., 0
    for rows in torch.arange(len(labels)).split(batch_size):
        if classification:
            if len(inputs)==3:
                f, v, m = [value[rows].to(device) for value in inputs]
                logits = model(f, v=v, mask=m)
            else:
                tokens, mask = [value[rows].to(device) for value in inputs]
                logits = model.classify(tokens, mask)
            loss = torch.nn.functional.cross_entropy(logits, labels[rows].to(device))
            weight = len(rows)
        else:
            tokens, mask = [value[rows].to(device) for value in inputs]
            loss = model.generative_loss(tokens, mask)
            weight = int(mask[:,1:].sum())
        total += float(loss)*weight; denominator += weight
    return {'loss': total/denominator, 'count': denominator}

def component_record(source_id, paths=(), status='completed'):
    return {'source_id': source_id, 'test_used': False, 'status': status,
            'artifacts_sha256': {path_string(path): sha256(path) for path in paths}}

def train_part_pipeline(train, validation, settings, seed, out, context, device='cpu'):
    nonnegative_input(train); nonnegative_input(validation)
    if settings.get('neural_stabilizers',PART_NEURAL_STABILIZERS)!=PART_NEURAL_STABILIZERS:
        raise ValueError('ParT uses the fixed pinned common neural stabilizers; no source-specific floors')
    torch.manual_seed(seed)
    normalizer = MaskedStandardizer.fit(train['x'], train['mask'], split='train')
    norm_path = Path(out)/'normalizer.json'
    atomic_json(norm_path, {**normalizer.to_dict(), 'fit_source_id': context['source_id'],
                           'fit_training_ids_sha256': ids_hash(train['ids'])})
    inputs, adapter = part_inputs(train['x'], train['mask'], normalizer, 'error')
    valid_inputs, _ = part_inputs(validation['x'], validation['mask'], normalizer, 'error')
    labels, valid_labels = torch.from_numpy(train['labels']), torch.from_numpy(validation['labels'])
    model, architecture = make_part(settings.get('profile', 'pilot'), 5)
    model = model.to(device)
    initial = weights_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.get('lr', .001),
                                 weight_decay=settings.get('weight_decay', .0001))
    def loss(rows):
        f, v, m = [value[rows].to(device) for value in inputs]
        return torch.nn.functional.cross_entropy(model(f, v=v, mask=m), labels[rows].to(device))
    detail = observed_fit(model, optimizer, loss,
        lambda: tensor_batches(model, valid_inputs, valid_labels, settings.get('batch_size', 64)),
        len(labels), settings.get('epochs', 20), settings.get('batch_size',64), seed,
        out, 'classifier', context, settings.get('selection', 'best_source_validation'))
    bundle = {'kind': 'part', 'state_dict': model.cpu().state_dict(), 'architecture': architecture,
              'profile': settings.get('profile','pilot'), 'num_classes': 5,
              'normalizer': normalizer.to_dict(), 'invalid_policy': 'error',
              'batch_size': settings.get('batch_size',64), 'normalizer_policy': 'assigned_source_train_only',
              'neural_stabilizers':PART_NEURAL_STABILIZERS}
    return bundle, {'classifier': detail, 'initial_classifier_weights_sha256': initial,
                    'adapter_diagnostics': adapter, 'neural_stabilizers':PART_NEURAL_STABILIZERS,
                    'p4_policy': 'Raw physical four-vectors; pT0 retained with authoritative true mask; pinned common neural log floors.'}

def prepare_tokens_new(data, normalizer, tokenizer, batch_size):
    x, mask = sort_nonnegative(data['x'], data['mask'])
    device = next(tokenizer.parameters()).device
    features = torch.from_numpy(normalizer.transform(x, mask)).to(device)
    valid = torch.from_numpy(mask).to(device)
    codes = []; tokenizer.eval()
    before = weights_hash(tokenizer)
    with torch.no_grad():
        for rows in torch.arange(len(x)).split(batch_size):
            _, _, value = tokenizer(features[rows], valid[rows]); codes.append(value.cpu())
    if weights_hash(tokenizer)!=before: raise PermissionError('Eval tokenization modified tokenizer')
    return token_sequences(torch.cat(codes), valid.cpu(), tokenizer.num_codes)

def train_omni_pipeline(train, validation, settings, seed, out, context, device='cpu'):
    nonnegative_input(train); nonnegative_input(validation)
    adapter_cfg = settings.get('feature_adapter', {})
    if adapter_cfg.get('name','train_rms_log1p_v1')!='train_rms_log1p_v1':
        raise ValueError('New utility requires the explicitly declared zero-safe common adapter')
    x, mask = sort_nonnegative(train['x'], train['mask'])
    vx, vm = sort_nonnegative(validation['x'], validation['mask'])
    normalizer = ZeroSafeTokenFeatures.fit(x, mask, adapter_cfg.get('variance_floor',1e-8))
    atomic_json(Path(out)/'normalizer.json', {**normalizer.state(), 'source_id': context['source_id'],
                'fit_training_ids_sha256': ids_hash(train['ids'])})
    features = torch.from_numpy(normalizer.transform(x, mask)).to(device)
    masks = torch.from_numpy(mask).to(device)
    valid_features = torch.from_numpy(normalizer.transform(vx, vm)).to(device)
    valid_masks = torch.from_numpy(vm).to(device)
    batch_size = settings.get('batch_size',64); alpha = settings.get('alpha',5.)
    torch.manual_seed(seed+1000000)
    tokenizer = JetNetTokenizer(settings['tokenizer']).to(device)
    if not (Path(out)/'resume_tokenizer.pt').exists():
        selected = np.random.default_rng(seed+1000000).choice(len(x), min(256,len(x)), replace=False)
        tokenizer.initialize_codebook(features[selected], masks[selected], seed+1000000)
    initial_path=Path(out)/'tokenizer_initial_components.json'
    if not initial_path.exists():
        atomic_json(initial_path, {'train':tokenizer_components(tokenizer,features,masks,batch_size,alpha),
            'source_validation':tokenizer_components(tokenizer,valid_features,valid_masks,batch_size,alpha),
            'weights_sha256':weights_hash(tokenizer),'stage':'after_train_only_kmeans_before_epoch1'})
    optimizer = torch.optim.AdamW(tokenizer.parameters(), lr=settings.get('lr',.001),
                                  weight_decay=settings.get('weight_decay',.01))
    def token_loss(rows):
        reconstructed, vq, _ = tokenizer(features[rows], masks[rows])
        return (reconstructed[masks[rows]]-features[rows][masks[rows]]).square().mean()+alpha*vq
    token_detail = observed_fit(tokenizer, optimizer, token_loss,
        lambda: {'loss': tokenizer_components(tokenizer, valid_features, valid_masks, batch_size, alpha)['total']},
        len(x), settings.get('tokenizer_epochs',80), batch_size, seed+1000000,
        out, 'tokenizer', context, 'fixed_final_epoch')
    tokenizer.eval().requires_grad_(False)
    components = {'train': tokenizer_components(tokenizer, features, masks, batch_size, alpha),
                  'source_validation': tokenizer_components(tokenizer, valid_features, valid_masks, batch_size, alpha)}
    atomic_json(Path(out)/'tokenizer_components.json', components)
    tokens, token_mask = prepare_tokens_new(train, normalizer, tokenizer, batch_size)
    valid_tokens, valid_mask = prepare_tokens_new(validation, normalizer, tokenizer, batch_size)
    code_values = tokens[(tokens>0)&(tokens<tokenizer.num_codes+1)].numpy()
    occupancy = np.bincount(code_values-1,minlength=tokenizer.num_codes)
    atomic_json(Path(out)/'tokenizer_occupancy.json', {'counts':occupancy.tolist(),'active_particles':int(occupancy.sum())})
    torch.manual_seed(seed+2000000)
    model = OmniJetBackbone(settings['backbone'], 5).to(device)
    optimizer = torch.optim.AdamW(list(model.backbone.parameters())+list(model.next_token.parameters()),
        lr=settings.get('lr',.001), weight_decay=settings.get('weight_decay',.01))
    ar_detail = observed_fit(model, optimizer,
        lambda rows: model.generative_loss(tokens[rows].to(device), token_mask[rows].to(device)),
        lambda: tensor_batches(model,(valid_tokens,valid_mask),torch.empty(len(valid_tokens)),batch_size,False),
        len(tokens), settings.get('autoregressive_epochs',settings.get('ar_epochs',20)), batch_size,
        seed+2000000, out,'autoregressive',context,settings.get('selection','best_source_validation'))
    from src.evaluation.utility_training import _fresh_head
    model.classifier = _fresh_head(settings['backbone'],5,seed).to(device)
    initial_head = weights_hash(model.classifier)
    labels, valid_labels = torch.from_numpy(train['labels']),torch.from_numpy(validation['labels'])
    optimizer = torch.optim.AdamW(list(model.backbone.parameters())+list(model.classifier.parameters()),
        lr=settings.get('lr',.001),weight_decay=settings.get('weight_decay',.01))
    classifier_detail = observed_fit(model,optimizer,
        lambda rows: torch.nn.functional.cross_entropy(model.classify(tokens[rows].to(device),token_mask[rows].to(device)),labels[rows].to(device)),
        lambda: tensor_batches(model,(valid_tokens,valid_mask),valid_labels,batch_size),
        len(tokens),settings.get('classifier_epochs',20),batch_size,seed,out,'classifier',context,
        settings.get('selection','best_source_validation'))
    bundle = {'kind':'omnijet_full_tstr_zero_safe_v2','tokenizer_state':tokenizer.cpu().state_dict(),
        'model_state':model.cpu().state_dict(),'normalizer':normalizer.state(),
        'tokenizer_config':settings['tokenizer'],'backbone_config':settings['backbone'],
        'num_classes':5,'batch_size':batch_size,'representation_fit_policy':'All train-fitted components belong only to assigned source; source-only validation selects AR/classifier.'}
    return bundle, {'tokenizer':token_detail,'autoregressive':ar_detail,'classifier':classifier_detail,
                    'initial_classifier_weights_sha256':initial_head,'tokenizer_components':components,
                    'train_code_occupancy':occupancy.tolist(),'adapter':normalizer.state()}

@torch.no_grad()
def predict_new(bundle,data,device='cpu'):
    nonnegative_input(data)
    if bundle['kind']=='part': return predict_final(bundle,data,device)
    if bundle['kind']!='omnijet_full_tstr_zero_safe_v2': raise ValueError('Wrong new-utility bundle type')
    normalizer=ZeroSafeTokenFeatures.from_state(bundle['normalizer'])
    tokenizer=JetNetTokenizer(bundle['tokenizer_config']).to(device)
    tokenizer.load_state_dict(bundle['tokenizer_state']);tokenizer.eval().requires_grad_(False)
    model=OmniJetBackbone(bundle['backbone_config'],5).to(device)
    model.load_state_dict(bundle['model_state']);model.eval().requires_grad_(False)
    tokens,mask=prepare_tokens_new(data,normalizer,tokenizer,bundle['batch_size'])
    probabilities=[model.classify(tokens[rows].to(device),mask[rows].to(device)).softmax(-1).cpu()
                   for rows in torch.arange(len(tokens)).split(bundle['batch_size'])]
    return torch.cat(probabilities).numpy(),input_diagnostics(data,enforce=False)
