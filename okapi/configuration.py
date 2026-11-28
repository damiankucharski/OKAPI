"""Fit and apply an interpretable, cost-sensitive configuration rule for a prediction pool."""

from collections.abc import Mapping, Sequence
from numbers import Integral, Real

import numpy as np

POOL_FEATURES = (
    "disagreement",
    "quality_spread",
    "gain_best",
    "residual_alignment",
    "effective_rank",
    "local_complementarity",
    "calibration_slope",
    "mean_brier",
)


def _boundaries(values, weights):
    unique, indices = np.unique(values, return_inverse=True)
    mass = np.bincount(indices, weights=weights)
    cumulative = np.cumsum(mass)
    cuts = np.searchsorted(cumulative, np.array([0.2, 0.4, 0.6, 0.8]) * cumulative[-1])
    return [float(unique[c] / 2 + unique[c + 1] / 2) for c in np.unique(cuts) if c + 1 < len(unique)]


def fit_configuration_policy(
    fingerprints: Sequence[Mapping],
    losses: Mapping[str, Sequence[float]],
    families: Sequence[str],
    *,
    max_depth: int = 2,
    min_family_count: int = 4,
    min_weight_fraction: float = 0.125,
    min_gain: float = 0.001,
) -> dict:
    """Fit a shallow rule on *development* banks and their separately measured losses.

    Each family receives equal total weight. Lower loss is better; mapping insertion
    order decides tied actions. No family name or count enters the resulting split
    decisions. The returned policy contains plain JSON-compatible values.
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, Integral) or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    if isinstance(min_family_count, bool) or not isinstance(min_family_count, Integral) or min_family_count < 1:
        raise ValueError("min_family_count must be a positive integer")
    if not isinstance(min_weight_fraction, Real) or not 0 < min_weight_fraction <= 0.5:
        raise ValueError("min_weight_fraction must be in (0, .5]")
    if not isinstance(min_gain, Real) or not np.isfinite(min_gain) or min_gain < 0:
        raise ValueError("min_gain must be finite and nonnegative")
    if not len(fingerprints) or len(fingerprints) != len(families):
        raise ValueError("Supply one family for each nonempty fingerprint row")
    if not all(isinstance(f, str) and f for f in families):
        raise ValueError("Supply a nonempty family name for every development bank")
    if not isinstance(losses, Mapping) or not losses or not all(isinstance(a, str) and a for a in losses):
        raise ValueError("Supply an ordered mapping of named actions to loss vectors")
    try:
        x = np.array([[row[name] for name in POOL_FEATURES] for row in fingerprints], dtype=float)
        risk = np.array(list(losses.values()), dtype=float).T
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("Provide all numeric pool features and aligned numeric action losses") from exc
    actions = list(losses)
    if risk.shape != (len(families), len(actions)) or x.shape != (len(families), len(POOL_FEATURES)):
        raise ValueError("Loss and feature shapes must match the number of development banks")
    if not np.isfinite(x).all() or not np.isfinite(risk).all():
        raise ValueError("Features and development losses must be finite")
    _, fam_idx, fam_sizes = np.unique(families, return_inverse=True, return_counts=True)
    weights = 1.0 / fam_sizes[fam_idx]

    def train(rows, depth):
        w = weights[rows]
        costs = np.average(risk[rows], axis=0, weights=w)
        action = int(np.argmin(costs))
        node = {
            "action": actions[action],
            "mean_losses": dict(zip(actions, costs.tolist(), strict=True)),
            "banks": len(rows),
            "families": len(np.unique(fam_idx[rows])),
        }
        if depth >= max_depth or len(rows) < 2 * min_family_count:
            return node

        best = None
        best_gain = 0.0
        for col, feature in enumerate(POOL_FEATURES):
            values = x[rows, col]
            for threshold in _boundaries(values, w):
                left = rows[values <= threshold]
                right = rows[values > threshold]
                if min(len(np.unique(fam_idx[part])) for part in (left, right)) < min_family_count:
                    continue
                if min(weights[part].sum() for part in (left, right)) < min_weight_fraction * w.sum() - 1e-12:
                    continue
                weighted_loss = sum(np.min(np.sum(risk[part] * weights[part, None], axis=0)) for part in (left, right)) / w.sum()
                gain = float(costs[action] - weighted_loss)
                if gain >= min_gain and gain > best_gain + 1e-12:
                    best = (feature, threshold, left, right)
                    best_gain = gain
        if best is not None:
            feature, threshold, left, right = best
            node.update(
                feature=feature,
                threshold=threshold,
                gain=best_gain,
                left=train(left, depth + 1),
                right=train(right, depth + 1),
            )
        return node

    return {
        "schema_version": 1,
        "features": list(POOL_FEATURES),
        "actions": actions,
        "tree": train(np.arange(len(families)), 0),
    }


def recommend(fingerprint: Mapping, policy: Mapping) -> dict:
    """Choose a configuration and return its feature values, thresholds and decision path."""
    if policy.get("schema_version") != 1:
        raise ValueError("Unsupported configuration policy schema")
    node = policy["tree"]
    path = []
    while "feature" in node:
        feature = node["feature"]
        if feature not in POOL_FEATURES or feature not in fingerprint:
            raise ValueError(f"Policy requires a known pool feature: {feature}")
        value = float(fingerprint[feature])
        threshold = float(node["threshold"])
        if not np.isfinite(value) or not np.isfinite(threshold):
            raise ValueError("Routing values and thresholds must be finite")
        direction = "left" if value <= threshold else "right"
        path.append({"feature": feature, "value": value, "threshold": threshold, "direction": direction})
        node = node[direction]
    action = node["action"]
    if action not in policy["actions"]:
        raise ValueError("Policy leaf contains an unknown action")
    return {"action": action, "path": path}


def recommend_for_pool(predictions, labels, policy: Mapping, *, groups=None) -> dict:
    """Choose once, before fitting the selected configuration on the new source bank."""
    from okapi.pool_diagnostics import pool_fingerprint

    fingerprint = pool_fingerprint(predictions, labels, groups=groups)
    return recommend(fingerprint, policy)
