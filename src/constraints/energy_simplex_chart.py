"""The paper's linear retained-energy coordinate chart."""
import numpy as np
from src.data.transforms import MaskedStandardizer

def encode_energy_amount(x, mask):
    x, active = MaskedStandardizer._validate(x, mask)
    safe = np.where(active[..., None], x, 0.).astype(np.float64)
    safe[..., 2] *= np.cosh(safe[..., 0])
    return safe


def decode_energy_amount(x, mask):
    x, active = MaskedStandardizer._validate(x, mask)
    safe = np.where(active[..., None], x, 0.).astype(np.float64)
    with np.errstate(over='ignore'):
        safe[..., 2] /= np.cosh(safe[..., 0])
    return safe
