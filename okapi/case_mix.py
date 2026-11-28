"""Estimate source-row weights for balancing observed context proportions across environments."""

from numbers import Integral, Real

import numpy as np

from okapi.environment_stability import _codes


def _ids(labels, codes):
    """JSON-compatible category IDs in the same first-appearance order as the codes."""
    _, first = np.unique(codes, return_index=True)
    return [value.item() if isinstance(value, np.generic) else value for value in labels[first]]


def case_mix_weights(environments, contexts, *, cap=None, min_cell=4):
    """Return mean-one training weights and JSON-compatible support diagnostics.

    Within each environment the uncapped estimator targets the pooled empirical
    context distribution while retaining the original environment proportions.
    A missing ID, either constant grouping or any joint count below min_cell
    yields exact unit weights. Supply at least one nonempty vector so the row
    count is known. IDs can be strings or finite real numbers.

    A finite cap >= 1 bounds the raw ratios before mean normalization. The
    largest final weight can therefore exceed the cap. The diagnostic raw_max
    is the largest proposed ratio among observed cells; it is None if group
    IDs are unavailable. cell_counts stores [environment index, context index,
    row count] for observed cells; omitted cells have zero observations. The
    category indices address environment_ids and context_ids. No class labels,
    predictions or test data enter the calculation.
    """
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, Real) or not np.isfinite(cap) or cap < 1):
        raise ValueError("cap must be None or a finite number >= 1")
    if isinstance(min_cell, bool) or not isinstance(min_cell, Integral) or min_cell < 1:
        raise ValueError("min_cell must be a positive integer")
    e = None if environments is None else np.asarray(environments, dtype=object)
    c = None if contexts is None else np.asarray(contexts, dtype=object)
    known = e if e is not None else c
    if known is None or known.ndim != 1 or not len(known):
        raise ValueError("Supply at least one nonempty vector of source grouping IDs")
    n = len(known)
    env, ctx = _codes(e, n, "environment"), _codes(c, n, "context")
    weights = np.ones(n, dtype=float)
    info = {
        "n_rows": n,
        "cap": None if cap is None else float(cap),
        "min_cell": int(min_cell),
        "raw_max": None,
        "final_max": 1.0,
        "effective_n": float(n),
        "clipped_rows": 0,
        "overlap": False,
        "min_observed_cell": None,
        "missing_cells": None,
        "cell_counts": [],
        "environment_ids": [] if env is None else _ids(e, env),
        "context_ids": [] if ctx is None else _ids(c, ctx),
    }
    if env is None or ctx is None:
        return weights, {**info, "reason": "missing_environments" if env is None else "missing_contexts"}

    env_counts, ctx_counts = np.bincount(env), np.bincount(ctx)
    cell, inverse, counts = np.unique(env * len(ctx_counts) + ctx, return_inverse=True, return_counts=True)
    i, j = np.divmod(cell, len(ctx_counts))
    missing = len(env_counts) * len(ctx_counts) - len(counts)
    ratios = env_counts[i].astype(float) * ctx_counts[j] / (n * counts.astype(float))
    info.update(
        cell_counts=np.column_stack((i, j, counts)).tolist(),
        missing_cells=missing,
        min_observed_cell=int(counts.min()),
        overlap=(missing == 0),
        raw_max=float(ratios.max()),
    )
    if len(env_counts) == 1:
        return weights, {**info, "reason": "single_environment"}
    if len(ctx_counts) == 1:
        return weights, {**info, "reason": "single_context"}
    if missing:
        return weights, {**info, "reason": "missing_overlap"}
    if counts.min() < min_cell:
        return weights, {**info, "reason": "insufficient_cell_count"}

    weights = ratios[inverse]
    if cap is not None:
        info["clipped_rows"] = int(np.sum(weights > cap))
        weights = np.minimum(weights, cap)
        weights /= weights.mean()
    info.update(reason="weighted", final_max=float(weights.max()), effective_n=float(np.square(weights.sum()) / np.dot(weights, weights)))
    return weights, info
