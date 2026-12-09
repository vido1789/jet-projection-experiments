"""JetNet-only kinematic inputs to the pinned official Particle Transformer.

This adapter does not synthesize PID, tracks, or unavailable absolute scales.
The official model's interaction embedding remains intact. Its internal log
floors regularize neural features; they are not physical-validity criteria.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from src.physics import four_vectors
from src.data.jetnet import sha256_file

ROOT = Path(__file__).resolve().parents[2]


def verify_vendor():
    """Hash-check each pinned source before loading external implementation."""
    manifests = {}
    for name in ("particle_transformer", "weaver_core"):
        directory = ROOT / "vendor" / name
        metadata = json.loads((directory / "manifest.json").read_text())
        for relative, info in metadata["files"].items():
            if sha256_file(directory / relative) != info["sha256"]:
                raise RuntimeError(f"Vendored upstream source hash differs: {name}/{relative}")
        manifests[name] = metadata
    return manifests


def make_part(profile="smoke", num_classes=2):
    verify_vendor()
    vendor_path = str(ROOT / "vendor/weaver_core")
    if vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)
    module = importlib.import_module("weaver.nn.model.ParticleTransformer")
    # Fail rather than silently using an installed, unpinned weaver release.
    if Path(module.__file__).resolve() != (ROOT / "vendor/weaver_core/weaver/nn/model/ParticleTransformer.py").resolve():
        raise RuntimeError("A different weaver installation was already imported")
    profiles = {
        "smoke": dict(embed_dims=(32, 64, 32), pair_embed_dims=(16, 16), num_heads=4, num_layers=2, num_cls_layers=1),
        "pilot": dict(embed_dims=(64, 128, 64), pair_embed_dims=(32, 32, 32), num_heads=4, num_layers=4, num_cls_layers=1),
        "paper": dict(embed_dims=(128, 512, 128), pair_embed_dims=(64, 64, 64), num_heads=8, num_layers=8, num_cls_layers=2),
    }
    if profile not in profiles:
        raise ValueError(f"Unknown ParT profile {profile}")
    config = dict(input_dim=3, num_classes=num_classes, pair_input_dim=4,
                  use_pre_activation_pair=False, fc_params=[], activation="gelu",
                  version=1, trim=False, for_inference=False, use_amp=False,
                  cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
                  **profiles[profile])
    return module.ParticleTransformer(**config), config


def part_inputs(x, mask, normalizer, invalid_policy="error"):
    """Return float32 (features[B,3,P], vectors[B,4,P], mask[B,1,P]).

    Features retain signed pT. Vectors use scale=1 and origins=0. Diagnostic
    mode accepts negative pT only as an explicit extension outside the physical
    input domain: E=abs(pT)*cosh(eta), signed px/py/pz, with every negative
    count reported. It does not modify the supplied x or remove any jet.
    """
    x, mask = np.asarray(x), np.asarray(mask)
    if x.ndim != 3 or x.shape[-1] != 3 or mask.shape != x.shape[:2]:
        raise ValueError("Expected physical x[B,P,3], mask[B,P]")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Mask must be binary")
    mask = mask.astype(bool)
    if np.any(mask.sum(1) == 0):
        raise ValueError("ParT requires at least one active particle per jet")
    if not np.all(np.isfinite(x[mask])):
        raise ValueError("Nonfinite active input: no silent filtering")
    negative = mask & (x[..., 2] < 0)
    if invalid_policy not in ("error", "diagnostic"):
        raise ValueError("Unknown invalid policy")
    if negative.any() and invalid_policy == "error":
        raise ValueError("Negative generated pT; explicit --invalid-policy diagnostic required for inclusive classifier diagnostics")
    p4 = four_vectors(x, mask, allow_negative_pt=invalid_policy == "diagnostic")
    if not np.isfinite(p4).all() or np.any(np.abs(p4) > np.finfo(np.float32).max):
        raise ValueError("Four-vector overflow in float32 classifier inputs: no clipping or silent filtering")
    vectors = np.transpose(p4[..., [1, 2, 3, 0]], (0, 2, 1)).astype(np.float32)
    features = np.transpose(normalizer.transform(x, mask), (0, 2, 1)).astype(np.float32)
    if not np.isfinite(vectors).all() or not np.isfinite(features).all():
        raise ValueError("Feature overflow: no clipping or silent filtering")
    diagnostics = {"jets": len(x), "active_particles": int(mask.sum()),
                   "negative_pt_particles": int(negative.sum()),
                   "jets_with_negative_pt": int(negative.any(axis=1).sum()),
                   "invalid_policy": invalid_policy, "dropped_jets": 0}
    return (torch.from_numpy(features), torch.from_numpy(vectors), torch.from_numpy(mask[:, None, :])), diagnostics
