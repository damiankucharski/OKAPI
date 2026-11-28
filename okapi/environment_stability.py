"""Compare provider Brier losses across observed source environments."""

from numbers import Integral, Real

import numpy as np

from okapi.paired_fitness import _group_index
from okapi.pool_diagnostics import _training_inputs


def _codes(values, rows, name):
    if values is None:
        return None
    values = np.asarray(values, dtype=object)
    if values.shape != (rows,):
        raise ValueError(f"Supply one {name} ID per source row")
    for value in values:
        if value is None or (isinstance(value, str) and value == "") or (isinstance(value, Real) and np.isnan(value)):
            return None
    return _group_index(values, rows)[0]


def environment_screen(x, y, environments, *, contexts=None, mode="raw", threshold=0.10, z=1.96, min_cell=8):
    """Flag at most one provider with an observed cross-environment discrepancy.

    Use aligned source probabilities [row, provider, class], class-index labels
    and one observed environment ID per row. A single probability channel
    represents the positive binary class. Adjusted mode requires one source
    context ID per row, uses pooled source context frequencies as fixed weights,
    and requires at least min_cell observations in every environment/context cell.
    Raw mode ignores contexts and requires two rows per environment.

    For each provider, score the largest absolute pairwise difference of environment
    Brier losses after subtracting z times the standard error of the difference.
    This error assumes independent rows, uses sample variances within cells and
    conditions on the common context weights. A unique largest provider score
    strictly above threshold sets 'drop' to its zero-based column index. All
    other cases retain the whole pool. The returned information is JSON-compatible.
    """
    if mode not in ("raw", "adjusted"):
        raise ValueError("mode must be 'raw' or 'adjusted'")
    for name, number in (("threshold", threshold), ("z", z)):
        if isinstance(number, bool) or not isinstance(number, Real) or not np.isfinite(number) or number < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if isinstance(min_cell, bool) or not isinstance(min_cell, Integral) or min_cell < 2:
        raise ValueError("min_cell must be an integer of at least two")
    predictions, target = _training_inputs(x, y)
    rows, providers, _ = predictions.shape
    info = {"drop": None, "scores": [None] * providers, "reason": "", "mode": mode}
    if providers == 1:
        return {**info, "reason": "single_provider"}
    env = _codes(environments, rows, "environment")
    if env is None:
        return {**info, "reason": "missing_environments"}
    env_count = int(env.max()) + 1
    if env_count < 2:
        return {**info, "reason": "single_environment"}
    context = _codes(contexts, rows, "context") if mode == "adjusted" else np.zeros(rows, dtype=np.intp)
    if context is None:
        return {**info, "reason": "missing_contexts"}
    context_count = int(context.max()) + 1
    n_cells = env_count * context_count
    minimum = int(min_cell) if mode == "adjusted" else 2
    if n_cells * minimum > rows:
        return {**info, "reason": "insufficient_cell_count"}
    membership = env * context_count + context
    counts = np.bincount(membership, minlength=n_cells)
    grid = counts.reshape(env_count, context_count)
    weights = grid.sum(axis=0) / rows
    info.update(cell_counts=grid.tolist(), context_weights=weights.tolist())
    if np.any(counts < minimum):
        return {**info, "reason": "insufficient_cell_count"}

    losses = np.square(predictions - target[:, None, :]).sum(axis=2)
    cell_means = np.zeros((n_cells, providers))
    np.add.at(cell_means, membership, losses)
    cell_means /= counts[:, None]
    squared_deviations = np.zeros_like(cell_means)
    np.add.at(squared_deviations, membership, np.square(losses - cell_means[membership]))
    cell_mean_variances = squared_deviations / (counts * (counts - 1))[:, None]
    shape = (env_count, context_count, providers)
    means = np.einsum("c,ecp->ep", weights, cell_means.reshape(shape))
    variances = np.einsum("c,ecp->ep", weights**2, cell_mean_variances.reshape(shape))
    scores = np.full(providers, -np.inf)
    for b in range(1, env_count):
        discrepancy = np.abs(means[:b] - means[b])
        pair_scores = discrepancy - z * np.sqrt(variances[:b] + variances[b])
        scores = np.maximum(scores, pair_scores.max(axis=0))
    info.update(scores=scores.tolist(), environment_means=means.tolist(), environment_se=np.sqrt(variances).tolist())
    best = float(scores.max())
    if best <= threshold:
        return {**info, "reason": "below_threshold"}
    winners = np.flatnonzero(scores == best)
    if len(winners) != 1:
        return {**info, "reason": "tied_maximum"}
    return {**info, "drop": int(winners[0]), "reason": "unique_above_threshold"}
