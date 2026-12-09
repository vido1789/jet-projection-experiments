"""Physical observables; no learned transformation or hidden physical clipping.

Coordinates are (..., particles, 3) = (eta_rel, phi_rel, pT_rel).
Constituents are assumed massless unless masses are explicitly supplied.
For massless particles a common eta shift is a longitudinal boost, so invariant
mass is independent of eta_origin. phi_origin is an arbitrary common rotation.
The reconstructed object always consists of retained, masked constituents.
"""

from __future__ import annotations

import numpy as np


def wrap_phi(phi):
    """Map radians to [-pi, pi), without changing momenta."""
    return (np.asarray(phi) + np.pi) % (2 * np.pi) - np.pi


def _validated(x, mask):
    x = np.asarray(x, dtype=np.float64)
    mask = np.asarray(mask)
    if x.ndim < 2 or x.shape[-1] != 3 or mask.shape != x.shape[:-1]:
        raise ValueError("Expected x (..., particles, 3), mask (..., particles)")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Mask must be binary")
    mask = mask.astype(bool)
    # np.where, before transcendental functions: invalid padded sentinels have
    # no effect, whereas NaN/Inf in a real particle remains explicitly visible.
    return np.where(mask[..., None], x, 0.0), mask


def four_vectors(x, mask, pt_scale=1.0, eta_origin=0.0, phi_origin=0.0,
                 constituent_masses=None, allow_negative_pt=False):
    """Return (..., particles, 4) in the order (E, px, py, pz).

    pt_scale and eta/phi origins are scalar or shape (...,) per jet. Units are
    those of pt_scale (GeV for JetNet globals); default gives normalized units.
    allow_negative_pt=True is only for diagnosing invalid generated samples:
    momentum remains signed while energy is nonnegative; validity is reported
    separately by jet_observables. Negative pT is never silently repaired.
    """
    x, mask = _validated(x, mask)
    scale = np.asarray(pt_scale, dtype=np.float64)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("pt_scale must be finite and strictly positive")
    pt = x[..., 2] * np.expand_dims(scale, -1)
    if not allow_negative_pt and np.any(pt[mask] < 0):
        raise ValueError("Negative physical constituent pT")
    eta = x[..., 0] + np.expand_dims(np.asarray(eta_origin), -1)
    phi = x[..., 1] + np.expand_dims(np.asarray(phi_origin), -1)
    eta = np.where(mask, eta, 0.0)
    phi = np.where(mask, phi, 0.0)
    masses = 0.0 if constituent_masses is None else np.asarray(constituent_masses)
    if np.any(np.asarray(masses) < 0):
        raise ValueError("Constituent masses must be nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        px = pt * np.cos(phi)
        py = pt * np.sin(phi)
        pz = pt * np.sinh(eta)
        energy = np.sqrt(np.asarray(masses) ** 2 + (pt * np.cosh(eta)) ** 2)
    p4 = np.stack((energy, px, py, pz), axis=-1)
    return np.where(mask[..., None], p4, 0.0)


def mass_from_four_vector(p4, roundoff_factor=64.0):
    """Mass and diagnostics, accepting only negative M² consistent with FP64.

    Raw M² is always returned. Significant spacelike/nonfinite four-vectors
    produce NaN mass, not sqrt(max(M², 0)). The threshold is 64 epsilon times
    E²+|p|² by default, and is itself returned for audit.
    """
    p4 = np.asarray(p4, dtype=np.float64)
    if p4.shape[-1] != 4:
        raise ValueError("Expected four-vector in order E,px,py,pz")
    with np.errstate(over="ignore", invalid="ignore"):
        e2 = p4[..., 0] ** 2
        p2 = np.sum(p4[..., 1:] ** 2, axis=-1)
        raw = e2 - p2
        tolerance = roundoff_factor * np.finfo(np.float64).eps * (e2 + p2)
    finite = np.all(np.isfinite(p4), axis=-1) & np.isfinite(raw)
    roundoff = finite & (raw < 0) & (raw >= -tolerance)
    valid = finite & ((raw >= 0) | roundoff)
    adjusted = np.where(roundoff, 0.0, raw)
    with np.errstate(invalid="ignore"):
        mass = np.where(valid, np.sqrt(adjusted), np.nan)
    return {"mass": mass, "mass2_raw": raw, "mass2_roundoff_tolerance": tolerance,
            "mass2_roundoff_corrected": roundoff, "mass2_valid": valid}


def jet_observables(x, mask, pt_scale=1.0, eta_origin=0.0, phi_origin=0.0,
                    allow_negative_pt=False):
    """Reconstruct retained-cloud observables and explicit validity flags."""
    x, mask = _validated(x, mask)
    p4 = four_vectors(x, mask, pt_scale, eta_origin, phi_origin,
                      allow_negative_pt=allow_negative_pt).sum(axis=-2)
    mass = mass_from_four_vector(p4)
    pt = np.hypot(p4[..., 1], p4[..., 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = np.arcsinh(p4[..., 3] / pt)
        rapidity = 0.5 * np.log((p4[..., 0] + p4[..., 3]) / (p4[..., 0] - p4[..., 3]))
    n_negative = np.sum(mask & (x[..., 2] < 0), axis=-1)
    n_nonfinite = np.sum(mask & ~np.all(np.isfinite(x), axis=-1), axis=-1)
    return {**mass, "four_vector": p4, "energy": p4[..., 0], "px": p4[..., 1],
            "py": p4[..., 2], "pz": p4[..., 3], "pt": pt, "eta": eta,
            "rapidity": rapidity, "phi": np.arctan2(p4[..., 2], p4[..., 1]),
            "scalar_pt_sum": np.sum(x[..., 2], axis=-1) * np.asarray(pt_scale),
            "multiplicity": mask.sum(axis=-1), "negative_pt_count": n_negative,
            "nonfinite_particle_count": n_nonfinite,
            "valid": mass["mass2_valid"] & (n_negative == 0) & (n_nonfinite == 0)}
