"""Score explicit particle-cloud files with the article's finite-sample metrics.

Adapted from the article's heldout_metrics.py. No dataset is opened on import;
the CLI only reads the paths supplied by the caller. Coordinates are ordered
(eta_rel, phi_rel, pt_rel), with an authoritative binary constituent mask.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

from scripts.revision_jet_analysis import quantities, sliced_w1
from src.evaluation.improvement_v2 import physical_eligibility, exact_cloud_duplicates

CLASSES = ("g", "q", "t", "w", "z")
EFP_ARGS = [("n==", 4), ("d==", 4), ("p==", 1)]
SCORES = ("D", "W1_M", "W1_P", "W1_ETA", "W1_PHI", "W1_PT", "W1_EFP", "coverage")


def load_clouds(path, xkey="x"):
    """Read the physical cloud schema; never infer a mask from nonzero energy."""
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in ("mask", "labels", "ids")}
        data["x"] = archive[xkey]
    x, mask, labels, ids = (data[key] for key in ("x", "mask", "labels", "ids"))
    if x.ndim != 3 or x.shape[-1] != 3 or mask.shape != x.shape[:2]:
        raise ValueError("Expected x[N,P,3] and mask[N,P]")
    if not np.isin(mask, [0, 1]).all() or labels.shape != (len(x),) or ids.shape != (len(x),):
        raise ValueError("Invalid binary mask, labels or native IDs")
    if not np.isin(labels, range(5)).all() or len(np.unique(ids)) != len(ids):
        raise ValueError("Class IDs must be 0..4 and native IDs must be unique")
    data["mask"] = mask.astype(bool)
    return data


def training_rows(data, membership=None):
    """Optionally select ordinary-token fitting IDs from a coordinate archive."""
    if membership is None:
        return data
    with np.load(membership, allow_pickle=False) as archive:
        ids = np.unique(archive["ids"][archive["labels"] < 5])
    keep = np.isin(data["ids"], ids)
    if keep.sum() != len(ids):
        raise ValueError("Some fitting IDs are missing or duplicated in the supplied train file")
    return subset(data, keep)


def fit_scaling(shape, class_id, direction_count=64, direction_seed=231159):
    """Training-only feature center, scale, median NN radius and fixed directions."""
    shape = np.asarray(shape, float)
    if len(shape) < 2 or shape.ndim != 2 or shape.shape[1] != 6 or not np.isfinite(shape).all():
        raise ValueError("Need at least two finite training feature rows of width six")
    center, scale = shape.mean(0), shape.std(0)
    if np.any(scale <= 1e-10):
        raise ValueError("Degenerate training observable")
    normalized = (shape - center) / scale
    radius = float(np.median(cKDTree(normalized).query(normalized, k=2)[0][:, 1]))
    directions = np.random.default_rng([direction_seed, class_id]).normal(size=(direction_count, 6))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return dict(center=center, scale=scale, radius=radius, directions=directions)


def feature_pack(x, mask):
    """The paper's six shapes, mass and EFPs, using active constituents only."""
    from jetnet import utils as jetutils
    mask = np.asarray(mask, bool)
    x = np.where(mask[..., None], np.asarray(x, float), 0.)
    shape, energy = quantities(x, mask)
    mass = jetutils.jet_features(x)["mass"]
    np.testing.assert_allclose(mass, shape[:, 0], atol=1e-7, rtol=1e-7)
    efp = jetutils.efps(x, efpset_args=EFP_ARGS, efp_jobs=1)
    if not np.isfinite(efp).all():
        raise ArithmeticError("Nonfinite EFP")
    return dict(x=x, mask=mask, shape=shape, energy=energy, mass=mass, efp=efp)


def subset(pack, take):
    return {key: value[take] for key, value in pack.items()}


def measure(sample, ref, scale):
    """Exact empirical W1 on all supplied rows, plus fixed-radius coverage.

    W1-P averages the three masked constituent-coordinate W1 values. W1-EFP
    averages the selected degree-four EFPs. Coverage is a fraction, not percent.
    These are finite-band comparisons, not an exact conditional-law guarantee.
    """
    if len(sample["mass"]) < 2 or len(ref["mass"]) < 2:
        return {key: None for key in SCORES}
    a = (sample["shape"] - scale["center"]) / scale["scale"]
    b = (ref["shape"] - scale["center"]) / scale["scale"]
    w1p = np.array([wasserstein_distance(sample["x"][sample["mask"]][:, j],
                                        ref["x"][ref["mask"]][:, j]) for j in range(3)])
    efp = [wasserstein_distance(sample["efp"][:, j], ref["efp"][:, j])
           for j in range(sample["efp"].shape[1])]
    return dict(D=sliced_w1(a, b, scale["directions"]),
                W1_M=float(wasserstein_distance(sample["mass"], ref["mass"])),
                W1_P=float(w1p.mean()), W1_ETA=float(w1p[0]), W1_PHI=float(w1p[1]),
                W1_PT=float(w1p[2]), W1_EFP=float(np.mean(efp)),
                coverage=float(np.mean(cKDTree(a).query(b)[0] <= scale["radius"])))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Physical fitting clouds, or raw training with --training-membership")
    parser.add_argument("--training-membership", type=Path, help="Coordinate train.npz; use unique ordinary-token fitting IDs")
    parser.add_argument("--reference", type=Path, required=True, help="Explicit reference NPZ; no automatic test selection")
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--sample-key", default="x", help="Cloud-array key; use CleanFull or CleanPulse for placement archives")
    parser.add_argument("--target", type=float, help="Retained-energy target; omit for the box-only population")
    parser.add_argument("--halfwidth", type=float, default=.025)
    parser.add_argument("--scaling", choices=("unit-band", "inclusive"), default="unit-band",
                        help="Original/timing: unit-band; geometry/placement: inclusive")
    parser.add_argument("--reject-band", action="store_true", help="Score only attempts in the target band, as for U rejection")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.halfwidth <= 0 or (args.target is not None and args.target <= 0):
        parser.error("Require a positive halfwidth and energy target")
    if args.reject_band and args.target is None:
        parser.error("--reject-band requires --target")
    train = training_rows(load_clouds(args.train), args.training_membership)
    reference = load_clouds(args.reference)
    sample = load_clouds(args.sample, args.sample_key)
    if np.intersect1d(train["ids"], reference["ids"]).size:
        raise ValueError("Fitting and reference native IDs overlap")
    train = subset(train, physical_eligibility(train["x"], train["mask"]))
    tf, te = quantities(train["x"].astype(float), train["mask"])
    valid_ref = physical_eligibility(reference["x"], reference["mask"])
    reference = subset(reference, valid_ref)
    valid = physical_eligibility(sample["x"], sample["mask"])
    rows = []
    for cl, name in enumerate(CLASSES):
        fit = train["labels"] == cl
        if args.scaling == "unit-band":
            fit &= abs(te - 1.) <= .025
        scale = fit_scaling(tf[fit], cl)
        original = sample["labels"] == cl
        active = original & valid
        candidate = feature_pack(sample["x"][active], sample["mask"][active]) if active.any() else None
        use = reference["labels"] == cl
        if not use.any():
            raise ValueError(f"No physical reference rows for class {name}")
        ref = feature_pack(reference["x"][use], reference["mask"][use])
        if args.target is not None:
            ref = subset(ref, abs(ref["energy"] - args.target) <= args.halfwidth)
        if candidate is None:
            candidate = subset(ref, np.zeros(len(ref["mass"]), bool))
        energy = candidate["energy"]
        feasible = len(energy) if args.target is None else int(np.sum(abs(energy - args.target) <= 2e-8))
        residual = None if args.target is None or len(energy) == 0 else float(np.max(abs(energy - args.target)))
        if args.reject_band:
            candidate = subset(candidate, abs(energy - args.target) <= args.halfwidth)
        rows.append(dict(jet_class=name, attempts=int(original.sum()), physical=int(active.sum()),
                         feasible=feasible, n_eval=len(candidate["mass"]), reference_rows=len(ref["mass"]),
                         max_energy_residual=residual,
                         duplicates=exact_cloud_duplicates(sample["x"][original], sample["mask"][original]),
                         **measure(candidate, ref, scale)))
    mean = {key: float(np.mean([row[key] for row in rows])) if all(row[key] is not None for row in rows) else None
            for key in SCORES}
    paths = {key: getattr(args, key) for key in ("train", "reference", "sample", "training_membership")
             if getattr(args, key) is not None}
    result = dict(target=args.target, halfwidth=args.halfwidth, scaling=args.scaling, sample_key=args.sample_key,
                  reject_band=args.reject_band, inputs={key: dict(path=str(path), sha256=sha(path)) for key, path in paths.items()},
                  efp_args=EFP_ARGS, direction_seed=231159, direction_count=64,
                  class_scores=rows, equal_class_mean=mean)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(mean, indent=2))


if __name__ == "__main__":
    main()
