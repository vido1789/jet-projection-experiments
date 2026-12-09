"""Cumulative constituent-energy profiles used in Figure 6 of the article.

Read one explicit physical-cloud NPZ. Repeated --key selects several arms in
a shared placement archive; ordinary sampler files use the default key x.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.metrics import CLASSES, load_clouds, sha
from src.evaluation.improvement_v2 import physical_eligibility


def ranked_fractions(clouds, masks, energy):
    """Original cumulative fractions, sorted within each jet before averaging."""
    x = clouds.astype(np.float64)
    amounts = np.where(masks, x[..., 2] * np.cosh(x[..., 0]), 0.0)
    np.testing.assert_allclose(amounts.sum(axis=1), energy, rtol=1e-12, atol=1e-12)
    ordered = np.sort(amounts, axis=1)[:, ::-1]
    shares = np.cumsum(ordered, axis=1) / energy[:, None]
    np.testing.assert_allclose(shares[:, -1], 1.0, rtol=0, atol=3e-14)
    np.testing.assert_allclose(shares[:, 0], amounts.max(axis=1) / energy)
    top_five = np.partition(amounts, -5, axis=1)[:, -5:]
    np.testing.assert_allclose(shares[:, 4], top_five.sum(axis=1) / energy)
    if np.any(np.diff(shares, axis=1) < -1e-14):
        raise ValueError("Cumulative energy fractions must be nondecreasing")
    return shares


def summarize(x, mask, labels, *, target, reference=False, halfwidth=.025):
    """Average jets within each class and then give the five classes equal weight."""
    valid = physical_eligibility(x, mask)
    if not reference and not valid.all():
        raise ValueError("Generated profiles require every supplied cloud to be physical")
    x, mask, labels = x[valid], mask[valid], labels[valid]
    energy = np.sum(np.where(mask, x[..., 2]*np.cosh(x[..., 0]), 0.), axis=1)
    if reference:
        keep = abs(energy-target) <= halfwidth
        x, mask, labels, energy = x[keep], mask[keep], labels[keep], energy[keep]
    elif len(energy) == 0 or np.max(abs(energy-target)) > 2e-8:
        raise ValueError("Generated retained energy differs from the requested target")
    profiles = ranked_fractions(x, mask, energy)
    rows = []
    for cl, name in enumerate(CLASSES):
        selected = profiles[labels == cl]
        if not len(selected):
            raise ValueError(f"Missing profile rows for class {name}")
        rows.append(dict(jet_class=name, n=len(selected), cumulative_fractions=selected.mean(axis=0).tolist()))
    equal_class = np.mean([row["cumulative_fractions"] for row in rows], axis=0)
    return dict(classes=rows, equal_class_mean=equal_class.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--key", action="append", help="Cloud-array key; repeat for CleanFull/PD/Final if present. Default: x")
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--reference", action="store_true", help="Select physical reference jets in the finite energy band")
    parser.add_argument("--halfwidth", type=float, default=.025)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.target <= 0 or args.halfwidth <= 0:
        parser.error("Target and halfwidth must be positive")
    results = {}
    for key in args.key or ["x"]:
        data = load_clouds(args.npz, key)
        if data["x"].shape[1] != 30:
            raise ValueError("Figure 6 uses the 30 retained slots of JetNet30")
        results[key] = summarize(data["x"], data["mask"], data["labels"], target=args.target,
                                 reference=args.reference, halfwidth=args.halfwidth)
    report = dict(input=str(args.npz), sha256=sha(args.npz), target=args.target,
                  reference=args.reference, halfwidth=args.halfwidth,
                  ranks=list(range(1, 31)), profiles=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
