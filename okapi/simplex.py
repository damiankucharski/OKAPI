"""Fit one native probability pool by deterministic direct search on the simplex."""

from collections.abc import Callable, Sequence

import numpy as np

from okapi.functions import scale_vector_to_sum_1
from okapi.globals import BACKEND as B
from okapi.globals import _passthrough, use_postprocessing_function
from okapi.node import ValueNode, WeightedMeanNode
from okapi.tree import Tree

# One full move can remove all other inputs. Finer sweeps allow mixtures.
_STEPS = (1.0, 0.5, 0.5, 0.25, 0.25, 0.125, 0.125, 0.0625, 0.0625, 0.03125, 0.03125, 0.015625, 0.015625)


def fit_simplex_tree(roots: Sequence[ValueNode], labels, *, objective: Callable, multiclass: bool = False, regularized: bool = True):
    """Return (native Tree, info) for a fitted convex combination of the supplied roots.

    Supply binary positive probabilities shaped (N,1), or multiclass probabilities
    shaped (N,C), with one integer label per row. The higher-is-better objective
    receives full (N,C) NumPy probabilities and labels for either task. If regularized,
    subtract sqrt(M/N) * sum((weight_i-1/M)**2) before comparing proposals. The
    coefficient is in the units of the objective. See docs/api/simplex.md.
    """
    roots = tuple(roots)
    if not roots or not all(isinstance(r, ValueNode) for r in roots):
        raise ValueError("Provide at least one bound ValueNode")
    if not callable(objective):
        raise TypeError("objective must be callable")
    if not isinstance(regularized, (bool, np.bool_)):
        raise ValueError("regularized must be boolean")
    y = np.asarray(B.to_numpy(labels) if hasattr(labels, "detach") else labels)
    if y.ndim != 1 or not y.size or y.dtype.kind not in "biu":
        raise ValueError("Supply one integer class label per row")
    columns = []
    postprocess = scale_vector_to_sum_1 if multiclass else _passthrough
    with B.no_grad(), use_postprocessing_function(postprocess):
        for root in roots:
            value = Tree(root.copy_subtree()).predict()
            p = np.asarray(B.to_numpy(value), dtype=np.float64)
            if p.ndim != 2 or len(p) != len(y) or not np.all((0 <= p) & (p <= 1)):
                raise ValueError("Each root must produce an aligned finite probability matrix")
            if multiclass:
                if p.shape[1] < 2 or not np.allclose(p.sum(1), 1.0, rtol=0.0, atol=1e-6):
                    raise ValueError("Multiclass rows must sum to one")
            elif p.shape[1] != 1:
                raise ValueError("Binary roots must provide one positive probability per row")
            if columns and p.shape != columns[0].shape:
                raise ValueError("All roots must have the same probability shape")
            columns.append(p)
    classes = columns[0].shape[1] if multiclass else 2
    if np.any((y < 0) | (y >= classes)):
        raise ValueError("A label falls outside the class axis")

    m = len(roots)
    uniform = np.full(m, 1 / m)
    strength = float(np.sqrt(m / len(y))) if regularized else 0.0

    def evaluate(p, weights):
        if multiclass:
            probabilities = p / p.sum(axis=1, keepdims=True)
        else:
            probabilities = np.column_stack((1 - p[:, 0], p[:, 0]))
        score = np.asarray(objective(probabilities, y))
        if score.ndim or score.dtype.kind not in "fiu" or not np.isfinite(score):
            raise ValueError("objective must return a finite scalar")
        penalty = strength * float(np.square(weights - uniform).sum())
        return float(score) - penalty, float(score), penalty

    weights = uniform.copy()
    prediction = np.mean(columns, axis=0)
    best = evaluate(prediction, weights)
    evaluations = 1
    for step in _STEPS if m > 1 else ():
        # Freeze the starting point until every provider has been considered.
        base_w, base_p = weights * (1 - step), prediction * (1 - step)
        for i, column in enumerate(columns):
            trial_w = base_w.copy()
            trial_w[i] += step
            trial_p = base_p + step * column
            trial = evaluate(trial_p, trial_w)
            evaluations += 1
            if trial[0] > best[0]:
                best, weights, prediction = trial, trial_w, trial_p

    active = np.flatnonzero(weights > 0)
    root = roots[active[0]].copy_subtree()
    if len(active) > 1:
        operands = [roots[i].copy_subtree() for i in active[1:]]
        root.add_child(WeightedMeanNode(operands, weights[active].tolist()))
    info = {
        "weights": weights.tolist(),
        "active_indices": active.tolist(),
        "lambda": strength,
        "raw_score": best[1],
        "penalty": best[2],
        "penalized_score": best[0],
        "evaluations": evaluations,
    }
    return Tree(root), info
