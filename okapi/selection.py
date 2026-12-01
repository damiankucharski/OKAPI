"""Statistically grounded Pareto-front selection (1-SE rule, zero extra splits)."""

from __future__ import annotations

from typing import Callable, Sequence, Tuple

import numpy as np

from okapi.globals import BACKEND as B
from okapi.lib_types import Tensor
from okapi.tree import Tree


def row_brier_loss(prediction, gt) -> np.ndarray:
    """Return per-sample Brier loss vector ``[N]`` for binary ``[N, 1]`` or multiclass ``[N, C]``."""
    p = np.asarray(B.to_numpy(prediction), dtype=np.float64)
    y = np.asarray(B.to_numpy(gt)).ravel().astype(np.int64)
    if p.ndim == 1:
        p = p[:, None]
    if p.shape[1] == 1:
        pos = np.clip(p[:, 0], 0.0, 1.0)
        return 2.0 * (pos - y) ** 2
    p_sum = p.sum(axis=1, keepdims=True)
    p_norm = np.where(p_sum > 0, p / np.maximum(p_sum, 1e-12), 1.0 / p.shape[1])
    onehot = np.eye(p.shape[1], dtype=np.float64)[y]
    return np.sum((p_norm - onehot) ** 2, axis=1)


def _distinct_models(tree: Tree) -> int:
    return len({node.id for node in tree.nodes.get("value_nodes", [])})


def select_pareto_1se(
    trees: Sequence[Tree],
    gt: Tensor,
    *,
    se_factor: float = 1.0,
    row_loss_fn: Callable[[Tensor, Tensor], np.ndarray] | None = None,
    complexity_mode: str = "dof",
) -> Tuple[Tree, dict]:
    """Select the most parsimonious Pareto tree within ``se_factor`` paired SEs of the best.

    Evaluates every candidate on the existing fitting labels without requiring an extra
    validation split. Setting ``se_factor=0.0`` recovers the empirical minimum-loss tree.
    With ``complexity_mode="dof"`` (default), parsimony accounts for both structural nodes
    and continuous operator degrees of freedom (``nodes_count + param_count``); with
    ``complexity_mode="nodes"``, only ``nodes_count`` is used.
    """
    if not trees:
        raise ValueError("Cannot select from an empty Pareto front")
    if se_factor < 0:
        raise ValueError("se_factor must be nonnegative")
    if complexity_mode not in ("dof", "nodes"):
        raise ValueError(f"Unknown complexity_mode: {complexity_mode!r} (expected 'dof' or 'nodes')")
    loss_fn = row_brier_loss if row_loss_fn is None else row_loss_fn
    losses = [np.asarray(loss_fn(tree.predict(clear_cache=True), gt), dtype=np.float64).ravel() for tree in trees]
    means = np.array([float(arr.mean()) for arr in losses], dtype=np.float64)
    best_idx = int(np.argmin(means))
    best_losses = losses[best_idx]
    n = len(best_losses)

    # Sort candidates from simplest to most complex.
    if complexity_mode == "dof":
        order = sorted(
            range(len(trees)),
            key=lambda i: (
                trees[i].total_complexity,
                trees[i].nodes_count,
                trees[i].param_count,
                _distinct_models(trees[i]),
                means[i],
            ),
        )
    else:
        order = sorted(
            range(len(trees)),
            key=lambda i: (trees[i].nodes_count, _distinct_models(trees[i]), means[i]),
        )
    chosen_idx = best_idx
    chosen_se = 0.0
    for idx in order:
        if idx == best_idx:
            chosen_idx = idx
            chosen_se = 0.0
            break
        diff = losses[idx] - best_losses
        mean_diff = float(diff.mean())
        se_diff = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        if mean_diff <= se_factor * se_diff + 1e-12:
            chosen_idx = idx
            chosen_se = se_diff
            break

    diagnostics = {
        "best_idx": best_idx,
        "best_nodes": trees[best_idx].nodes_count,
        "best_params": trees[best_idx].param_count,
        "best_complexity": trees[best_idx].total_complexity,
        "best_mean_loss": float(means[best_idx]),
        "chosen_idx": chosen_idx,
        "chosen_nodes": trees[chosen_idx].nodes_count,
        "chosen_params": trees[chosen_idx].param_count,
        "chosen_complexity": trees[chosen_idx].total_complexity,
        "chosen_mean_loss": float(means[chosen_idx]),
        "paired_se": chosen_se,
        "se_factor": float(se_factor),
        "complexity_mode": complexity_mode,
    }
    return trees[chosen_idx], diagnostics
