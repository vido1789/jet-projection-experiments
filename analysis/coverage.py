"""Calibrate fixed-radius coverage with training-versus-reference draws.

The article uses 100 draws of 320 distinct fitting jets per class, seed
20261207, and the original class-specific scaling and radius. These draws
describe finite sampling from one pool; they are not independent model fits.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from analysis.metrics import CLASSES, load_clouds, training_rows, subset, sha
from src.evaluation.improvement_v2 import physical_eligibility


def features(data):
    """Stable four-vector calculation used by the original coverage calibration."""
    keep = physical_eligibility(data["x"], data["mask"])
    data = subset(data, keep)
    eta, phi, p = np.where(data["mask"][..., None], data["x"], 0).astype(float).transpose(2, 0, 1)
    energy = (p * np.cosh(eta)).sum(1)
    px, py, pz = (p * np.cos(phi)).sum(1), (p * np.sin(phi)).sum(1), (p * np.sinh(eta)).sum(1)
    norm = np.sqrt(px * px + py * py + pz * pz)
    mass = np.sqrt(np.maximum(0, (energy - norm) * (energy + norm)))
    fraction = p / p.sum(1)[:, None]
    eta_center = (fraction * eta).sum(1)
    phi_delta = np.angle(np.exp(1j * (phi - np.arctan2(py, px)[:, None])))
    r2 = (eta - eta_center[:, None]) ** 2 + phi_delta ** 2
    obs = np.column_stack((mass, np.hypot(px, py), fraction.max(1), np.linalg.norm(fraction, axis=1),
                           (fraction * np.hypot(eta, phi)).sum(1), (fraction * r2).sum(1)))
    return obs, energy, data["labels"], data["ids"]


def calibrate(fit, reference, geometry, n=320, replicates=100, seed=20261207):
    """Inputs are already physical and band-selected feature/label/ID arrays."""
    if n < 1 or replicates < 1:
        raise ValueError("Draw size and replicate count must be positive")
    if np.intersect1d(fit["ids"], reference["ids"]).size:
        raise ValueError("Fitting and reference native IDs overlap")
    if len(np.unique(fit["ids"])) != len(fit["ids"]) or len(np.unique(reference["ids"])) != len(reference["ids"]):
        raise ValueError("Native IDs must identify distinct jets")
    records, pools = [], []
    for cl, name in enumerate(CLASSES):
        g = geometry[cl]
        center, scale, radius = np.asarray(g["center"]), np.asarray(g["scale"]), float(g["radius"])
        if center.shape != (6,) or scale.shape != (6,) or np.any(scale <= 0) or radius < 0:
            raise ValueError("Invalid saved feature geometry")
        candidates = (fit["shape"][fit["labels"] == cl] - center) / scale
        targets = (reference["shape"][reference["labels"] == cl] - center) / scale
        if len(candidates) < n or len(targets) == 0:
            raise ValueError(f"Insufficient candidate/reference rows for class {name}")
        pools.append(dict(jet_class=name, candidate_rows=len(candidates), reference_rows=len(targets), radius=radius))
        for rep in range(replicates):
            rng = np.random.default_rng(np.random.SeedSequence([seed, rep, cl]))
            chosen = rng.choice(len(candidates), n, replace=False)
            nearest = cKDTree(candidates[chosen]).query(targets, k=1)[0]
            records.append(dict(replicate=rep, jet_class=name, coverage=float(np.mean(nearest <= radius))))
    summaries = []
    for name in (*CLASSES, "equal_class_mean"):
        if name == "equal_class_mean":
            values = np.array([np.mean([r["coverage"] for r in records if r["replicate"] == rep])
                               for rep in range(replicates)])
        else:
            values = np.array([r["coverage"] for r in records if r["jet_class"] == name])
        summaries.append(dict(jet_class=name, mean=float(values.mean()), median=float(np.median(values)),
                              minimum=float(values.min()), maximum=float(values.max())))
    return records, dict(pools=pools, summaries=summaries, replicates=replicates, sample_size_per_class=n, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--training-membership", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True, help="Saved reference.json containing the five class centers/scales/radii")
    parser.add_argument("--target", type=float, default=1.)
    parser.add_argument("--halfwidth", type=float, default=.025)
    parser.add_argument("--count", type=int, default=320)
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.target <= 0 or args.halfwidth <= 0:
        parser.error("Target and halfwidth must be positive")
    train = training_rows(load_clouds(args.train), args.training_membership)
    reference = load_clouds(args.reference)
    if np.intersect1d(train["ids"], reference["ids"]).size:
        raise ValueError("Fitting and reference native IDs overlap")
    populations = []
    for data in (train, reference):
        shape, energy, labels, ids = features(data)
        band = abs(energy - args.target) <= args.halfwidth
        populations.append(dict(shape=shape[band], labels=labels[band], ids=ids[band]))
    saved = json.loads(args.geometry.read_text())["classes"]
    geometry = {int(item["jet_class"]): item for item in saved}
    if set(geometry) != set(range(5)):
        raise ValueError("Expected exactly five class geometries")
    rows, result = calibrate(*populations, geometry, n=args.count, replicates=args.replicates)
    paths = {key: getattr(args, key) for key in ("train", "reference", "geometry", "training_membership")
             if getattr(args, key) is not None}
    result.update(target=args.target, halfwidth=args.halfwidth,
                  inputs={key: dict(path=str(path), sha256=sha(path)) for key, path in paths.items()},
                  interpretation="Descriptive repeated sampling from a fixed fitting pool; no model-training confidence interval.")
    args.out.mkdir(parents=True)
    with (args.out / "coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summaries"], indent=2))


if __name__ == "__main__":
    main()
