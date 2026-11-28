"""Select one native arithmetic-pooling tree by training-set Brier."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from okapi.paired_fitness import _as_array, arithmetic_mean_tree
from okapi.prediction_pull import _probability_matrix
from okapi.temperature import _active_tensor
from okapi.tree import Tree


def fit_brier_ranked_prefix(providers: Mapping, labels) -> tuple[Tree, dict]:
    """Rank providers by Brier, then return the equal-weight prefix with the least Brier.

    Supply ordered ID-to-probabilities bindings: each provider has shape (N, 1)
    for binary positive probabilities, or (N, C) for full class probabilities.
    A binary (N,) array is treated as (N, 1). Labels are class indices. Tied
    individual scores keep mapping order; tied prefix losses keep the shortest.
    Losses use both binary channels, floor probabilities at 1e-12 and normalize
    rows before scoring. The returned native tree binds the winning providers
    in ranked order and uses the input channel count, including one for binary
    positive probabilities. Only the selected bindings are needed for prediction.
    """
    if not isinstance(providers, Mapping) or not providers:
        raise ValueError("Supply a nonempty ordered mapping of provider IDs to probabilities")
    ids = tuple(providers)
    if any(isinstance(key, bool) or not isinstance(key, (Integral, str)) for key in ids):
        raise ValueError("Provider IDs must be strings or integers")
    arrays = [_probability_matrix(providers[key]) for key in ids]
    rows, channels = arrays[0].shape
    if any(a.shape != (rows, channels) for a in arrays):
        raise ValueError("All providers must have the same row and class axes")
    classes = 2 if channels == 1 else channels
    y = _as_array(labels)
    if y.shape not in {(rows,), (rows, 1)} or y.dtype.kind not in "biuf":
        raise ValueError("Supply one integer class index per row")
    y = y.reshape(-1)
    if not np.isfinite(y).all() or np.any(y != np.floor(y)) or np.any((y < 0) | (y >= classes)):
        raise ValueError("Labels must index the supplied classes")

    target = np.eye(classes)[y.astype(np.intp)]
    full = [np.column_stack((1 - a[:, 0], a[:, 0])) for a in arrays] if channels == 1 else arrays

    def brier(p):
        bounded = np.maximum(p, 1e-12)
        normalized = bounded / bounded.sum(axis=1, keepdims=True)
        return float(np.square(normalized - target).sum(axis=1).mean())

    individual = [brier(p) for p in full]
    rank = np.argsort(individual, kind="stable")
    subtotal = np.zeros_like(target)
    prefix = []
    for size, idx in enumerate(rank, 1):
        subtotal += full[idx]
        prefix.append(brier(subtotal / size))
    selected = rank[: int(np.argmin(prefix)) + 1]
    operands = {}
    for idx in selected:
        value = providers[ids[idx]]
        native = value.detach().reshape(rows, channels) if hasattr(value, "detach") else arrays[idx]
        operands[ids[idx]] = _active_tensor(native)
    info = {
        "ranked_ids": tuple(ids[i] for i in rank),
        "selected_ids": tuple(operands),
        "individual_brier": dict(zip(ids, individual, strict=True)),
        "prefix_brier": tuple(prefix),
        "evaluations": 2 * len(ids),
    }
    return arithmetic_mean_tree(operands), info
