"""Ranking metrics and bootstrap confidence intervals for the benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 0


def precision_at_k(ranked: Sequence[str], relevant: set[str] | Sequence[str], k: int = 5) -> float:
    """|top k ∩ relevant| / k. Always divides by k, even if fewer than k results came back."""
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(ranked[:k]) & set(relevant)) / k


def hit_at_k(ranked: Sequence[str], relevant: set[str] | Sequence[str], k: int = 5) -> float:
    """1.0 if any of the top k is relevant, else 0.0. Averaged over profiles, this is the hit rate."""
    if k <= 0:
        raise ValueError("k must be positive")
    return 1.0 if set(ranked[:k]) & set(relevant) else 0.0


@dataclass(frozen=True)
class Estimate:
    mean: float
    low: float
    high: float

    def as_dict(self) -> dict:
        # Round away float noise (e.g. -7e-18 for a zero difference) so reports don't show "-0.000".
        return {k: round(v, 10) + 0.0 for k, v in (("mean", self.mean), ("ci_low", self.low), ("ci_high", self.high))}


def bootstrap_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Estimate:
    """Mean with a percentile bootstrap CI, resampling profiles with replacement."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return Estimate(float(x.mean()), float(low), float(high))


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    confidence: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Estimate:
    """Mean of (a - b) per profile, with a bootstrap CI that resamples the same profiles for both."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired values must have the same length")
    return bootstrap_ci(a - b, confidence=confidence, n_resamples=n_resamples, seed=seed)
