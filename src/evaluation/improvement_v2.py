"""Physical eligibility and permutation-invariant exact duplicate counts."""
import hashlib
import numpy as np

def physical_eligibility(x, mask):
    x, raw_mask = np.asarray(x, float), np.asarray(mask)
    if not np.all((raw_mask == 0) | (raw_mask == 1)):
        raise ValueError('mask must be binary')
    mask = raw_mask.astype(bool)
    if x.shape[:-1] != mask.shape or x.shape[-1] != 3:
        raise ValueError('state/mask mismatch')
    return (np.isfinite(x).all((1, 2)) & mask.any(1)
            & np.all(np.where(mask, x[..., 2] >= 0, True), axis=1)
            & np.all(np.where(mask, np.abs(x[..., 0]) <= 1, True), axis=1)
            & np.all(np.where(mask, np.abs(x[..., 1]) <= 1, True), axis=1)
            & np.all(np.where(mask[..., None], True, x == 0), axis=(1, 2))
            & (np.where(mask, x[..., 2], 0).sum(1) > 0))


def exact_cloud_duplicates(x, mask):
    x, raw_mask = np.asarray(x), np.asarray(mask)
    if x.shape[:-1] != raw_mask.shape or not np.all((raw_mask == 0) | (raw_mask == 1)):
        raise ValueError('invalid cloud mask')
    mask = raw_mask.astype(bool)
    hashes = []
    for row, active in zip(x, mask):
        cloud = np.asarray(row[active], dtype='<f8').copy()
        cloud[cloud == 0] = 0
        order = np.lexsort((cloud[:, 2], cloud[:, 1], cloud[:, 0]))
        hashes.append(hashlib.sha256(cloud[order].tobytes()).hexdigest())
    return len(hashes) - len(set(hashes))
