"""Invertible linear coordinates fitted exclusively to active train particles."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MaskedStandardizer:
    mean: np.ndarray
    std: np.ndarray
    fitted_split: str = "train"
    n_active: int = 0

    def __post_init__(self):
        object.__setattr__(self, "mean", np.asarray(self.mean, dtype=np.float64))
        object.__setattr__(self, "std", np.asarray(self.std, dtype=np.float64))
        if self.mean.shape != (3,) or self.std.shape != (3,):
            raise ValueError("Three feature means/stds required")
        if self.fitted_split != "train":
            raise ValueError("Normalization may only be fitted on train")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.std)) or np.any(self.std <= 0):
            raise ValueError("Nonfinite mean or nonpositive std")

    @classmethod
    def fit(cls, x, mask, split="train"):
        if split != "train":
            raise ValueError("Fitting preprocessing on validation/test is forbidden")
        x, mask = cls._validate(x, mask)
        active = np.asarray(x[mask], dtype=np.float64)
        if not len(active) or not np.all(np.isfinite(active)):
            raise ValueError("Empty/nonfinite training features")
        std = active.std(axis=0, ddof=0)
        if np.any(std <= np.finfo(np.float64).eps):
            raise ValueError("Degenerate feature; define an explicit alternative")
        return cls(active.mean(axis=0), std, "train", len(active))

    @staticmethod
    def _validate(x, mask):
        x, mask = np.asarray(x), np.asarray(mask)
        if x.ndim < 2 or x.shape[-1] != 3 or mask.shape != x.shape[:-1]:
            raise ValueError("x/mask shape mismatch")
        if not np.all((mask == 0) | (mask == 1)):
            raise ValueError("Mask must be binary")
        return x, mask.astype(bool)

    def transform(self, x, mask):
        x, mask = self._validate(x, mask)
        safe = np.where(mask[..., None], x, self.mean)
        return np.where(mask[..., None], (safe - self.mean) / self.std, 0.0)

    def inverse(self, x, mask):
        x, mask = self._validate(x, mask)
        safe = np.where(mask[..., None], x, 0.0)
        return np.where(mask[..., None], safe * self.std + self.mean, 0.0)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(),
                "fitted_split": self.fitted_split, "n_active": self.n_active,
                "features": ["eta_rel", "phi_rel", "pt_rel"],
                "formula": "standardized=(physical-mean)/std; padding=0",
                "physical_projection_metric_weights": (1 / self.std ** 2).tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mean"], d["std"], d.get("fitted_split", "train"), d.get("n_active", 0))
