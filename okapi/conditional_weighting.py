"""Use evidence across training environments to decide whether to balance case mix."""

from itertools import combinations
from numbers import Integral, Real

import numpy as np

from okapi.case_mix import case_mix_weights
from okapi.environment_stability import environment_screen


def _indices(indices, n):
    if indices is None:
        return np.arange(n)
    idx = np.asarray(indices)
    if idx.dtype.kind == "b":
        if idx.shape != (n,):
            raise ValueError("The diagnostic mask must contain one Boolean per row")
        return np.flatnonzero(idx)
    if idx.ndim != 1 or (len(idx) and idx.dtype.kind not in "iu"):
        raise ValueError("Supply a vector of integer diagnostic row indices")
    if len(idx) and (idx.min() < 0 or idx.max() >= n or len(np.unique(idx)) != len(idx)):
        raise ValueError("Diagnostic row indices must be distinct and in range")
    return np.sort(idx.astype(np.intp))


def _grouping(labels, n, name):
    if labels is None:
        return None
    array = np.asarray(labels, dtype=object)
    if array.shape != (n,):
        raise ValueError(f"Supply one {name} ID per source row")
    return array


def _halves(idx, env, ctx, seed):
    """Shuffle within each cell, allocating its odd row to successive alternate halves."""
    cells = {}
    for row in idx:
        cells.setdefault((env[row], ctx[row]), []).append(row)
    rng = np.random.default_rng(seed)
    parts = [[], []]
    start = 0
    for rows in cells.values():
        order = rng.permutation(rows)
        parts[start].extend(order[::2])
        parts[1 - start].extend(order[1::2])
        start = (start + len(order)) % 2
    return [np.sort(np.array(rows, dtype=np.intp)) for rows in parts]


def _screen(x, y, e, c, idx, mode, *, threshold, z, min_cell):
    env = None if e is None else e[idx]
    ctx = None if c is None else c[idx]
    return environment_screen(x[idx], y[idx], env, contexts=ctx, mode=mode, threshold=threshold, z=z, min_cell=min_cell)


def _env_index(env, idx):
    return {key: i for i, key in enumerate(dict.fromkeys(env[idx].tolist()))}


def _largest_pair(info, env, idx, provider):
    mean = np.asarray(info["environment_means"])[:, provider]
    se = np.asarray(info["environment_se"])[:, provider]
    ids = list(_env_index(env, idx))
    pairs = combinations(range(len(ids)), 2)

    def lower(pair):
        i, j = pair
        return abs(mean[i] - mean[j]) - 1.96 * np.hypot(se[i], se[j])

    a, b = max(pairs, key=lower)
    return (ids[a], ids[b]), float(mean[a] - mean[b]), float(lower((a, b)))


def _replicate(x, y, env, ctx, idx, provider, full, seed):
    pair, delta, pair_score = _largest_pair(full, env, idx, provider)
    halves = _halves(idx, env, ctx, seed)
    selected, differences, reasons = [], [], []
    for part in halves:
        screen = _screen(x, y, env, ctx, part, "adjusted", threshold=0.05, z=1.0, min_cell=4)
        selected.append(screen["drop"])
        reasons.append(screen["reason"])
        lookup = _env_index(env, part)
        local = screen.get("environment_means")
        if local is None or not all(label in lookup for label in pair):
            differences.append(None)
        else:
            differences.append(float(local[lookup[pair[0]]][provider] - local[lookup[pair[1]]][provider]))
    same_provider = all(winner == provider for winner in selected)
    same_direction = all(item is not None and delta * item > 0 for item in differences)
    if not same_provider:
        reason = "provider_not_replicated"
    elif not same_direction:
        reason = "direction_not_replicated"
    else:
        reason = "replicated"
    return {
        "environment_pair": [k.item() if isinstance(k, np.generic) else k for k in pair],
        "full_difference": delta,
        "full_pair_score": pair_score,
        "half_sizes": [len(part) for part in halves],
        "half_providers": selected,
        "half_differences": differences,
        "half_reasons": reasons,
        "reason": reason,
    }


def conditional_case_mix_weights(x, y, environments, contexts, *, mode="single", strength=1.0, seed=0, diagnostic_indices=None):
    """Return one weight per source row and an audit trail for the source-only decision.

    The single gate requires an adjusted provider screen on diagnostic rows;
    raw uses unadjusted environment means. Replicated additionally requires
    the same provider in two stratified halves and matching directions of
    loss change on the full diagnostic sample's most discrepant environment
    pair. A passed gate estimates case-mix ratios from all source rows and
    tests uncapped, then capped-at-two weights for an effective fraction of
    at least 0.65. Any unsupported step returns uniform weights. Interpolate
    the accepted weights towards ones by setting strength between zero and one.
    """
    if mode not in ("single", "raw", "replicated"):
        raise ValueError("mode must be 'single', 'raw' or 'replicated'")
    if isinstance(strength, bool) or not isinstance(strength, Real) or not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 3 or min(x.shape) == 0 or y.shape not in ((len(x),), (len(x), 1)):
        raise ValueError("Supply forecasts [row, provider, class] and one class index per row")
    n = len(x)
    env = _grouping(environments, n, "environment")
    ctx = _grouping(contexts, n, "context")
    idx = _indices(diagnostic_indices, n)
    uniform = np.ones(n, dtype=float)
    trace = {
        "mode": mode,
        "strength": float(strength),
        "gate_active": False,
        "gate_provider": None,
        "action": "native",
        "reason": "no_diagnostic_rows",
        "n_diagnostic": len(idx),
        "full_screen": None,
        "replication": None,
        "effective_n": float(n),
        "weight_max": 1.0,
    }
    if not len(idx):
        return uniform, trace
    screen_mode = "raw" if mode == "raw" else "adjusted"
    full = _screen(x, y, env, ctx, idx, screen_mode, threshold=0.10, z=1.96, min_cell=8)
    provider = full["drop"]
    trace.update(
        gate_provider=provider, reason=full["reason"], full_screen={"provider": provider, "reason": full["reason"], "scores": full["scores"]}
    )
    if provider is None:
        return uniform, trace
    if mode == "replicated":
        replication = _replicate(x, y, env, ctx, idx, provider, full, seed)
        trace["replication"] = replication
        if replication["reason"] != "replicated":
            return uniform, {**trace, "reason": replication["reason"]}
    trace["gate_active"] = True
    if strength == 0:
        return uniform, {**trace, "reason": "zero_strength"}
    for action, cap in (("full", None), ("cap2", 2.0)):
        weights, info = case_mix_weights(env, ctx, cap=cap, min_cell=4)
        if info["reason"] != "weighted":
            return uniform, {**trace, "reason": info["reason"]}
        if info["effective_n"] >= 0.65 * n:
            if strength < 1:
                weights = (1.0 - strength) + strength * weights
            return weights, {
                **trace,
                "action": action,
                "reason": "weighted",
                "weight_max": float(weights.max()),
                "effective_n": float(weights.sum() ** 2 / np.dot(weights, weights)),
            }
    return uniform, {**trace, "reason": "insufficient_effective_fraction"}
