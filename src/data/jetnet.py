"""Original class-wise split identifiers; this helper reads no particle data."""
import hashlib
import h5py
import numpy as np
CLASS_TO_ID = {"g":0,"q":1,"t":2,"w":3,"z":4}

def make_splits(n, class_name, seed=20261002, fractions=(0.7, 0.15, 0.15)):
    if class_name not in CLASS_TO_ID or n < 0:
        raise ValueError("Invalid class or number of rows")
    if len(fractions) != 3 or any(f < 0 for f in fractions) or not np.isclose(sum(fractions), 1):
        raise ValueError("Expected train/validation/test fractions summing to one")
    rng = np.random.default_rng(np.random.SeedSequence([seed, CLASS_TO_ID[class_name]]))
    permutation = rng.permutation(n)
    a, b = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
    return {"train": permutation[:a], "validation": permutation[a:b], "test": permutation[b:]}


def sha256_file(path, blocksize=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(blocksize), b""):
            h.update(chunk)
    return h.hexdigest()

def ids_hash(ids):
    return hashlib.sha256("\n".join(map(str, ids)).encode("utf-8")).hexdigest()


def inspect_schema(path):
    """Only HDF5 metadata; never reads any test physics features."""
    with h5py.File(path, "r") as f:
        return {k: {"shape": list(f[k].shape), "dtype": str(f[k].dtype)} for k in f.keys()}
