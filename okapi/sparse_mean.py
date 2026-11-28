"""Construct a small native arithmetic mean that approximates the full provider mean."""

from collections.abc import Mapping
from math import ceil, sqrt
from numbers import Integral

import numpy as np

from okapi.paired_fitness import arithmetic_mean_tree
from okapi.prediction_pull import _probability_matrix
from okapi.tree import Tree


def sparse_mean_size(n_providers: int) -> int:
    """Default operand count for approximation of a pool of n_providers."""
    if isinstance(n_providers, bool) or not isinstance(n_providers, Integral) or n_providers < 1:
        raise ValueError("n_providers must be a positive integer")
    return min(n_providers, max(2, ceil(sqrt(n_providers))))


def sparse_mean_tree(tensors: Mapping, k: int | None = None) -> tuple[Tree, tuple]:
    """Greedily choose k distinct providers to approximate their full source mean.

    The mapping supplies aligned [row, class] forecasts (or one positive-class
    probability per row). At each step choose the provider whose addition has
    the smallest squared error to the all-provider mean over these rows. Ties
    use mapping order. Return a native tree with operands in mapping order
    and the provider identifiers in selection order. Only those operands are
    needed at inference.
    """
    n_providers = len(tensors)
    default_size = sparse_mean_size(n_providers)
    if k is None:
        k = default_size
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) or not 1 <= k <= n_providers:
        raise ValueError("k must be an integer between one and the provider count")

    keys = tuple(tensors)
    columns = np.stack([_probability_matrix(tensors[key]) for key in keys])
    center = columns.mean(axis=0)
    subtotal = np.zeros_like(center)
    chosen = np.zeros(n_providers, dtype=bool)
    order = []
    for step in range(1, k + 1):
        # Dividing each error by step**2 would give the literal average's loss.
        error = columns - (step * center - subtotal)
        loss = np.einsum("mnc,mnc->m", error, error)
        loss[chosen] = np.inf
        index = int(np.argmin(loss))
        chosen[index] = True
        order.append(keys[index])
        subtotal += columns[index]

    operands = {key: tensors[key] for i, key in enumerate(keys) if chosen[i]}
    return arithmetic_mean_tree(operands), tuple(order)
