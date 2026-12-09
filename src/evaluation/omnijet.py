"""JetNet adapter executing pinned OmniJet and MIT VQTorch scientific layers.

OmniJet sources are downloaded privately by prepare_omnijet.py; class ASTs are
executed unchanged to avoid unrelated Lightning/Hydra/logging dependencies.
Explicit adaptations: train-only normalized log(pT_rel), valid-only VQ and loss,
CPU k-means initialization, reduced dimensions, and a new JetNet class head.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]


def verify_sources():
    manifests = {}
    for name in ('omnijet_alpha', 'vqtorch'):
        manifest = json.loads((ROOT / 'vendor' / name / 'manifest.json').read_text())
        directory = ROOT / ('.tools' if name == 'omnijet_alpha' else 'vendor') / name
        for relative, entry in manifest['files'].items():
            path = directory / relative
            if not path.exists():
                raise FileNotFoundError(f'{path}: run python scripts/prepare_utility_sources.py')
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise RuntimeError(f'Upstream hash mismatch: {path}')
        manifests[name] = manifest
    return manifests


def official_classes():
    """Select complete upstream class definitions, without changing their ASTs."""
    verify_sources()
    for path in (ROOT / '.tools/omnijet_deps', ROOT / 'vendor/vqtorch'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from vqtorch.nn import VectorQuant
    namespace = {'torch': torch, 'nn': nn, 'F': F, 'VectorQuant': VectorQuant}
    selections = {
        'vqvae.py': ['NormformerBlock', 'Transformer', 'VQVAETransformer'],
        'gpt_model.py': ['MultiHeadAttention', 'FeedForward', 'GPT_DecoderBlock', 'BackboneModel'],
        'backbone.py': ['NextTokenPredictionHead', 'ClassificationHead'],
    }
    for filename, names in selections.items():
        path = ROOT / '.tools/omnijet_alpha/gabbro/models' / filename
        tree = ast.parse(path.read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
        if [n.name for n in nodes] != names:
            raise RuntimeError('Unexpected upstream class definitions/order')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def sort_particles(x, mask):
    x, mask = np.asarray(x), np.asarray(mask)
    if x.ndim != 3 or x.shape[-1] != 3 or mask.shape != x.shape[:2]:
        raise ValueError('Expected x[B,P,3] in eta,phi,pT order and mask[B,P]')
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError('Mask must be binary')
    mask = mask.astype(bool)
    if not mask.any(1).all() or not np.isfinite(x[mask]).all():
        raise ValueError('Empty jet or nonfinite active particle')
    if (x[..., 2][mask] <= 0).any():
        raise ValueError('Tokenizer log(pT_rel) requires strictly positive active pT; no silent repair')
    # Stable descending pT; masked values cannot influence rank or contents.
    order = np.argsort(-np.where(mask, x[..., 2], -np.inf), axis=1, kind='stable')
    out_mask = np.take_along_axis(mask, order, axis=1)
    out = np.take_along_axis(x, order[..., None], axis=1).copy()
    out[~out_mask] = 0
    out[..., 1] = np.arctan2(np.sin(out[..., 1]), np.cos(out[..., 1]))
    return out, out_mask


class TokenFeatures:
    """Normalization of [log(pT_rel),eta_rel,phi_rel], fit on train only."""
    def __init__(self, mean, scale):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)

    @staticmethod
    def raw(x, mask):
        values = np.zeros_like(x, dtype=np.float64)
        values[..., 0][mask] = np.log(x[..., 2][mask])
        values[..., 1:] = x[..., :2]
        values[~mask] = 0
        return values

    @classmethod
    def fit(cls, x, mask):
        values = cls.raw(x, mask)[mask]
        return cls(values.mean(0), np.maximum(values.std(0), 1e-8))

    def transform(self, x, mask):
        values = ((self.raw(x, mask) - self.mean) / self.scale).astype(np.float32)
        values[~mask] = 0
        return values

    def inverse(self, values, mask):
        raw = np.asarray(values, dtype=np.float64) * self.scale + self.mean
        x = np.zeros_like(raw)
        x[..., :2] = raw[..., 1:]
        x[..., 1] = np.arctan2(np.sin(x[..., 1]), np.cos(x[..., 1]))
        x[..., 2][mask] = np.exp(raw[..., 0][mask])
        x[~mask] = 0
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite reconstruction; no clipping')
        return x

    def state(self):
        return {'mean': self.mean.tolist(), 'scale': self.scale.tolist(),
                'feature_order': ['log_pt_rel', 'eta_rel', 'phi_rel'], 'fit_split': 'train'}


class JetNetTokenizer(nn.Module):
    def __init__(self, config):
        super().__init__()
        classes = official_classes()
        self.core = classes['VQVAETransformer'](**config)
        self.num_codes = config['vq_kwargs']['num_codes']

    @torch.no_grad()
    def initialize_codebook(self, features, mask, seed):
        """CPU k-means++ on train encodings, excluding padding entirely."""
        from sklearn.cluster import KMeans
        self.eval()
        z = self.core.encoder(features, mask)[mask].cpu().numpy()
        rng = np.random.default_rng(seed)
        if len(z) > 8192:
            z = z[rng.choice(len(z), 8192, replace=False)]
        km = KMeans(n_clusters=self.num_codes, n_init=1, max_iter=50, random_state=seed)
        km.fit(z)
        self.core.vqlayer.codebook.weight.copy_(torch.as_tensor(km.cluster_centers_, device=features.device))
        return {'algorithm': 'sklearn.KMeans k-means++', 'fit_split': 'train',
                'n_latents': len(z), 'inertia': float(km.inertia_), 'iterations': int(km.n_iter_)}

    def forward(self, features, mask):
        # Unlike upstream rectangular VQ, padding cannot update the codebook,
        # commitment loss, occupancy, or replacement counts.
        z = self.core.encoder(features, mask)
        active_z, info = self.core.vqlayer(z[mask].unsqueeze(0))
        quantized = torch.zeros_like(z)
        quantized[mask] = active_z.squeeze(0)
        reconstructed = self.core.decoder(quantized, mask)
        codes = torch.full(mask.shape, -1, dtype=torch.long, device=mask.device)
        codes[mask] = info['q'].reshape(-1)
        return reconstructed, info['loss'], codes


def token_sequences(codes, mask, num_codes):
    """Official BOS=0, particle=code+1, EOS=K+1; padding=0 with false mask."""
    if codes.shape != mask.shape or not mask.any(1).all():
        raise ValueError('Invalid code shape or empty jet')
    if ((codes[mask] < 0) | (codes[mask] >= num_codes)).any():
        raise ValueError('Particle code outside codebook')
    batch, particles = mask.shape
    tokens = torch.zeros((batch, particles + 2), dtype=torch.long, device=codes.device)
    valid = torch.zeros_like(tokens, dtype=torch.bool)
    for row in range(batch):
        active = codes[row][mask[row]] + 1
        length = len(active)
        tokens[row, 1:length + 1] = active
        tokens[row, length + 1] = num_codes + 1
        valid[row, :length + 2] = True
    return tokens, valid


class OmniJetBackbone(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        classes = official_classes()
        self.backbone = classes['BackboneModel'](**config)
        self.next_token = classes['NextTokenPredictionHead'](config['embedding_dim'], config['vocab_size'])
        self.classifier = classes['ClassificationHead'](model_kwargs={
            'embedding_dim': config['embedding_dim'], 'n_out_nodes': num_classes})

    def generative_loss(self, tokens, mask):
        logits = self.next_token(self.backbone(tokens[:, :-1], mask[:, :-1]))
        # Upstream Lightning averages padding targets; this adapter excludes them.
        return F.cross_entropy(logits[mask[:, 1:]], tokens[:, 1:][mask[:, 1:]])

    def classify(self, tokens, mask):
        return self.classifier(self.backbone(tokens, mask), mask)
