"""Explicit clean-energy conditioning for a separate development backbone.

The scalar is an externally supplied physical energy, never an estimate of
the noisy state.  Its standardization is fitted on training energies only.
The original unconditioned PointDenoiser and diffusion kernel are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from src.models.diffusion import PointDenoiser


@dataclass(frozen=True)
class EnergyConditionStats:
    mean: float
    std: float
    count: int
    fitted_split: str = 'train'
    definition: str = 'sum_active(pt_rel*cosh(eta_rel)); physical clean coordinates'
    variance_convention: str = 'population standard deviation (ddof=0)'


def masked_clean_energy(clean_physical, mask):
    """Independent float64 clean energy with authoritative, nonempty masks.

    Coordinate order is (eta_rel, phi_rel, pt_rel).  Padding, including NaN
    placeholders, does not contribute.  No sum(pt)=1 assumption is imposed.
    """
    x = np.asarray(clean_physical, dtype=np.float64)
    raw = np.asarray(mask)
    if x.ndim != 3 or x.shape[-1] != 3 or raw.shape != x.shape[:-1]:
        raise ValueError('Expected clean clouds [B,N,3] and masks [B,N]')
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError('Authoritative binary masks required')
    active = raw.astype(bool)
    if np.any(active.sum(-1) == 0):
        raise ValueError('Energy conditions require nonempty masked clouds')
    safe = np.where(active[..., None], x, 0.)
    if not np.all(np.isfinite(safe)) or np.any(safe[..., 2][active] < 0):
        raise ValueError('Active physical coordinates must be finite with nonnegative pt')
    with np.errstate(over='ignore', invalid='ignore'):
        energy = np.sum(safe[..., 2] * np.cosh(safe[..., 0]), axis=1, dtype=np.float64)
    if np.any(~np.isfinite(energy)) or np.any(energy <= 0):
        raise ValueError('Energy conditions must be finite and strictly positive')
    return energy


def fit_energy_condition_stats(energies, *, split):
    """Fit once on the full clean training population, without validation."""
    if split != 'train':
        raise ValueError('Energy condition statistics may be fitted on train only')
    values = np.asarray(energies, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError('At least two finite positive training energies required')
    mean, std = float(values.mean()), float(values.std(ddof=0))
    if not np.isfinite(std) or std <= 0:
        raise ValueError('Training energy variance must be strictly positive')
    return EnergyConditionStats(mean=mean, std=std, count=len(values))


class EnergyPointDenoiser(PointDenoiser):
    """PointDenoiser plus an MLP embedding of a physical clean-energy scalar.

    ``forward(x,t,mask,labels,energy)`` requires one external energy per jet.
    Every call receives its condition explicitly; no mutable condition or
    inference from a noisy input is used.  Buffers record the train-only
    scale in every raw/EMA checkpoint.  The additional MLP has shape
    1 -> width -> width and is added to the existing shared jet context.
    """
    conditioning = 'energy'

    def __init__(self, width=64, layers=3, heads=4, classes=5, *, energy_mean, energy_std):
        if width < 4 or width % 2 or width % heads:
            raise ValueError('Even width >=4 divisible by attention heads required')
        if not np.isfinite(energy_mean) or not np.isfinite(energy_std) or energy_std <= 0:
            raise ValueError('Finite train energy mean and positive standard deviation required')
        super().__init__(width=width, layers=layers, heads=heads, classes=classes)
        self.register_buffer('energy_mean', torch.tensor(float(energy_mean), dtype=torch.float64))
        self.register_buffer('energy_std', torch.tensor(float(energy_std), dtype=torch.float64))
        self.energy_embedding = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x, t, mask, labels, energy):
        if mask.dtype != torch.bool or mask.shape != x.shape[:-1]:
            raise ValueError('Boolean authoritative mask with cloud shape required')
        energy = torch.as_tensor(energy, device=x.device, dtype=x.dtype)
        if energy.shape == (len(x), 1):
            energy = energy[:, 0]
        if energy.shape != (len(x),):
            raise ValueError('One explicitly supplied physical energy per jet required')
        if not torch.all(torch.isfinite(energy) & (energy > 0)):
            raise ValueError('Physical energy conditions must be finite and positive')
        normalized = ((energy - self.energy_mean.to(x.dtype)) / self.energy_std.to(x.dtype))[:, None]
        frequencies = torch.exp(torch.arange(self.width // 2, device=x.device, dtype=x.dtype)
                                * (-math.log(10000) / (self.width // 2 - 1)))
        phase = t[:, None] * frequencies[None] * 1000
        embedding = self.time(torch.cat((phase.sin(), phase.cos()), -1))
        context = (embedding + self.label(labels)
                   + self.count(mask.sum(-1, keepdim=True).to(x.dtype) / x.shape[1])
                   + self.energy_embedding(normalized))
        hidden = self.input(torch.where(mask[..., None], x, 0)) + context[:, None, :]
        hidden = self.blocks(hidden, src_key_padding_mask=~mask)
        return torch.where(mask[..., None], self.output(hidden), 0)
