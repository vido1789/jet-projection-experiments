"""Permutation-equivariant epsilon prediction and a discrete cosine DDPM.

Inputs are linearly standardized (eta_rel, phi_rel, pt_rel). Padding is absent
from attention, noise, loss and output. This is a reduced research baseline,
not a reproduction of Particle Transformer, PC-JeDi or OmniJet-Alpha.
"""
from __future__ import annotations
import math
import torch
from torch import nn


class PointDenoiser(nn.Module):
    def __init__(self, width=64, layers=3, heads=4, classes=5):
        super().__init__()
        self.width = width
        self.input = nn.Linear(3, width)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.label = nn.Embedding(classes, width)
        self.count = nn.Linear(1, width)
        block = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def forward(self, x, t, mask, labels):
        frequencies = torch.exp(torch.arange(self.width // 2, device=x.device,
                                            dtype=x.dtype) * (-math.log(10000) / (self.width // 2 - 1)))
        phase = t[:, None] * frequencies[None] * 1000
        embedding = self.time(torch.cat((phase.sin(), phase.cos()), -1))
        context = embedding + self.label(labels) + self.count(mask.sum(-1, keepdim=True).to(x.dtype) / x.shape[1])
        hidden = self.input(torch.where(mask[..., None], x, 0)) + context[:, None, :]
        hidden = self.blocks(hidden, src_key_padding_mask=~mask)
        return torch.where(mask[..., None], self.output(hidden), 0)


class CosineDDPM:
    def __init__(self, steps=100, device="cpu", dtype=torch.float32):
        if steps < 2:
            raise ValueError("DDPM requires at least two steps")
        grid = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        cumulative = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        self.beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999).to(device=device, dtype=dtype)
        self.alpha = 1 - self.beta
        self.abar = torch.cumprod(self.alpha, dim=0)
        previous = torch.cat((torch.ones(1, device=device, dtype=dtype), self.abar[:-1]))
        self.posterior_variance = self.beta * (1 - previous) / (1 - self.abar)
        self.steps = steps

    def corrupt(self, clean, indices, noise, mask):
        abar = self.abar[indices, None, None]
        return torch.where(mask[..., None], abar.sqrt() * clean + (1 - abar).sqrt() * noise, 0)

    def reverse(self, x, predicted_noise, index, noise, mask):
        mean = (x - self.beta[index] / (1 - self.abar[index]).sqrt() * predicted_noise) / self.alpha[index].sqrt()
        proposal = mean + self.posterior_variance[index].sqrt() * noise
        return torch.where(mask[..., None], proposal, 0)

    def target(self, clean, noise, indices, prediction="epsilon"):
        if prediction == "epsilon":
            return noise
        if prediction == "v":
            abar = self.abar[indices, None, None]
            return abar.sqrt() * noise - (1 - abar).sqrt() * clean
        raise ValueError(prediction)

    def predicted_epsilon(self, noisy, prediction_value, indices, prediction="epsilon"):
        if prediction == "epsilon":
            return prediction_value
        if prediction == "v":
            abar = self.abar[indices]
            while abar.ndim < noisy.ndim:
                abar = abar.unsqueeze(-1)
            return (1 - abar).sqrt() * noisy + abar.sqrt() * prediction_value
        raise ValueError(prediction)

    def reverse_v(self, x, predicted_v, index, noise, mask):
        # Algebraic simplification avoids subtracting nearly equal x-epsilon at
        # high noise: abar_j/alpha_j = abar_{j-1}. No clipping is introduced.
        previous_abar = self.abar[index - 1] if index > 0 else torch.ones_like(self.abar[0])
        mean = self.alpha[index].sqrt() * x - self.beta[index] * previous_abar.sqrt() / (1 - self.abar[index]).sqrt() * predicted_v
        return torch.where(mask[..., None], mean + self.posterior_variance[index].sqrt() * noise, 0)


def masked_noise_loss(prediction, target, mask):
    squared = torch.where(mask[..., None], (prediction - target).square(), 0)
    return (squared.sum((1, 2)) / (3 * mask.sum(1).clamp_min(1))).mean()
