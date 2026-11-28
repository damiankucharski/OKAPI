"""Summarize the geometry and empirical quality of aligned training-set forecasts."""

import numpy as np

from okapi.paired_fitness import _group_index

POOL_FEATURES = (
    "disagreement",
    "quality_spread",
    "gain_best",
    "residual_alignment",
    "effective_rank",
    "local_complementarity",
    "calibration_slope",
    "mean_brier",
    "gain_best_se",
    "independent_units",
)


def _training_inputs(predictions, labels):
    x = np.asarray(predictions)
    if x.ndim != 3 or min(x.shape) == 0 or x.dtype.kind not in "iuf":
        raise ValueError("Supply a nonempty numeric probability tensor [rows, providers, classes]")
    x = x.astype(float, copy=False)
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Each prediction must be a finite probability")
    if x.shape[-1] == 1:
        x = np.concatenate((1 - x, x), axis=2)
    elif not np.allclose(x.sum(axis=-1), 1, atol=1e-6, rtol=0):
        raise ValueError("Each provider forecast must sum to one")
    y = np.asarray(labels)
    if y.shape == (len(x), 1):
        y = y[:, 0]
    if y.shape != (len(x),) or y.dtype.kind not in "biuf":
        raise ValueError("Supply one numeric class index per row")
    if not np.isfinite(y).all() or np.any((y < 0) | (y >= x.shape[2])) or np.any(y != np.floor(y)):
        raise ValueError("Labels must index the supplied class axis")
    return x, np.eye(x.shape[-1])[y.astype(int)]


def _gain_uncertainty(gain, groups):
    if groups is None:
        return (gain.std(ddof=1) / np.sqrt(len(gain)) if len(gain) > 1 else 0.0), len(gain)
    membership, counts = _group_index(groups, len(gain))
    units = len(counts)
    if units < 2:
        return 0.0, units
    # A one-way cluster-robust standard error of the equally row-weighted mean.
    residual_sums = np.bincount(membership, weights=gain - gain.mean())
    se = np.sqrt(units / (units - 1)) * np.linalg.norm(residual_sums) / len(gain)
    return se, units


def pool_fingerprint(predictions, labels, groups=None) -> dict[str, float]:
    """Describe one fit bank using source forecast probabilities, class indices and optional group IDs.

    Predictions have shape [rows, providers, classes]. A single channel contains positive-class
    probabilities. Multi-channel inputs sum to one per provider. Features are insensitive to row,
    provider and consistently relabeled class permutations. All loss quantities use full-class Brier.
    """
    x, targets = _training_inputs(predictions, labels)
    n, m, c = x.shape
    mean = x.mean(axis=1)
    mean_losses = np.square(mean - targets).sum(axis=1)
    error = x - targets[:, None, :]
    losses = np.square(error).sum(axis=2)
    qualities = losses.mean(axis=0)
    # Tied best providers receive equal weight in the diagnostic standard error.
    best = np.isclose(qualities, qualities.min(), rtol=0, atol=1e-12)
    se, units = _gain_uncertainty(mean_losses - losses[:, best].mean(axis=1), groups)

    residuals = error.transpose(1, 0, 2).reshape(m, n * c)
    norms = np.linalg.norm(residuals, axis=1, keepdims=True)
    normalized = np.divide(residuals, norms, out=np.zeros_like(residuals), where=norms > 0)
    # Off-diagonal cosine sum via the squared norm of the sum of normalized vectors.
    pair_sum = np.square(normalized.sum(axis=0)).sum() - np.square(normalized).sum()
    alignment = np.clip(pair_sum / (m * (m - 1)), -1, 1) if m > 1 else 0.0

    centered = (x - 1 / c).transpose(1, 0, 2).reshape(m, n * c)
    gram = centered @ centered.T
    norm2 = np.square(gram).sum()
    effective_rank = np.square(np.trace(gram)) / (m * norm2) if norm2 > 0 else 0.0

    direction = mean - 1 / c
    length2 = np.square(direction).sum()
    slope = np.sum(direction * (targets - 1 / c)) / length2 if length2 > n * np.finfo(float).eps else 1.0
    return {
        "disagreement": float(np.square(x - mean[:, None, :]).sum(axis=2).mean()),
        "quality_spread": float(qualities.std()),
        "gain_best": float(mean_losses.mean() - qualities.min()),
        "residual_alignment": float(alignment),
        "effective_rank": float(effective_rank),
        "local_complementarity": float(qualities.min() - losses.min(axis=1).mean()),
        "calibration_slope": float(np.clip(slope, -4, 4)),
        "mean_brier": float(mean_losses.mean()),
        "gain_best_se": float(se),
        "independent_units": float(units),
    }
