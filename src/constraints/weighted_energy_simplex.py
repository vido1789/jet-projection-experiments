"""Projection of standardized angle/energy clouds into a box and a weighted simplex."""
import torch

from src.data.transforms import MaskedStandardizer


ENERGY_BIN_BOUNDS = (-1.0, -0.25, 0.25, 1.0)


def noise_quarter(forward_index):
    """Generation order: quarter zero is the highest forward noise."""
    if not 0 <= forward_index < 100:
        raise ValueError("Expected a forward index from 0 to 99")
    return (99 - forward_index) // 25


def weighted_simplex(energy, variance, mask, target=1.0):
    """Return the physical projection under positive diagonal variances, batched.

    The KKT multiplier is found by sorting e_i/v_i. Centering those ratios
    before the cumulative sum avoids subtracting a large common offset at
    the end. The caller supplies nonempty masks and finite, positive active
    variances; inactive slots need not hold meaningful values.
    """
    energy = energy.double()
    variance = torch.broadcast_to(torch.as_tensor(variance, device=energy.device,
                                                   dtype=torch.float64), energy.shape)
    variance = torch.where(mask, variance, 1.0)
    ratio = torch.where(mask, energy / variance, -torch.inf)
    centered = ratio - ratio.amax(dim=-1, keepdim=True)
    ordered, indices = centered.sort(dim=-1, descending=True)
    active = mask.gather(-1, indices)
    ordered_v = torch.where(active, variance.gather(-1, indices), 0.0)
    weighted = torch.where(active, ordered, 0.0) * ordered_v
    candidates = (weighted.cumsum(-1) - target) / ordered_v.cumsum(-1)
    last = ((ordered > candidates) & active).sum(-1, keepdim=True) - 1
    shift = candidates.gather(-1, last.clamp_min(0))
    return torch.where(mask, variance * (centered - shift).clamp_min(0), 0.0)


class TorchWeightedSimplex:
    """Freeze the per-particle metric at the input of each projection call."""

    def __init__(self, normalizer, mask, labels=None, variance_table=None):
        if isinstance(normalizer, dict):
            normalizer = MaskedStandardizer.from_dict(normalizer)
        if mask.ndim != 2 or mask.dtype != torch.bool or not bool(mask.any(dim=1).all()):
            raise ValueError("Every input cloud needs a nonempty boolean mask")
        self.mask = mask
        dev = mask.device
        self.mean = torch.as_tensor(normalizer.mean, device=dev, dtype=torch.float64)
        self.std = torch.as_tensor(normalizer.std, device=dev, dtype=torch.float64)
        bottom = self.mean.new_tensor([-1, -1, 0])
        top = self.mean.new_tensor([1, 1, torch.inf])
        lo, hi = (bottom - self.mean) / self.std, (top - self.mean) / self.std
        self.lo = torch.where(lo*self.std + self.mean < bottom,
                              torch.nextafter(lo, torch.full_like(lo, torch.inf)), lo)
        self.hi = torch.where(hi*self.std + self.mean > top,
                              torch.nextafter(hi, torch.full_like(hi, -torch.inf)), hi)
        self.bounds = self.mean.new_tensor(ENERGY_BIN_BOUNDS)
        self.variance_table = None
        self.unit = self.mean.new_ones(())
        if variance_table is not None:
            table = torch.as_tensor(variance_table, device=dev, dtype=torch.float64)
            if table.shape != (5, 4, 5) or not bool((torch.isfinite(table) & (table > 0)).all()):
                raise ValueError("Expected finite positive variances for 5 classes, 4 quarters, 5 bins")
            labels = torch.as_tensor(labels, device=dev, dtype=torch.long)
            if labels.shape != (len(mask),) or not bool(((labels >= 0) & (labels < 5)).all()):
                raise ValueError("Expected one physical class 0..4 per cloud")
            self.variance_table = table
            self.labels = labels[:, None]

    def __call__(self, state, forward_index):
        if state.shape != (*self.mask.shape, 3):
            raise ValueError("The state must align with the fixed particle mask")
        quarter = noise_quarter(forward_index)
        state = state.double()
        variance = self.unit
        if self.variance_table is not None:
            bins = torch.bucketize(state[..., 2].contiguous(), self.bounds)
            variance = self.variance_table[self.labels, quarter, bins]
        amounts = state[..., 2]*self.std[2] + self.mean[2]
        physical = weighted_simplex(amounts, variance, self.mask)
        projected = torch.cat((state[..., :2], ((physical-self.mean[2])/self.std[2])[..., None]), dim=-1)
        return torch.where(self.mask[..., None], torch.clamp(projected, min=self.lo, max=self.hi), 0.0)
