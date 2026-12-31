"""Statistically grounded Pareto-front selection (1-SE rule, zero extra splits)."""

from __future__ import annotations

from typing import Callable, Sequence, Tuple

import numpy as np

from okapi.globals import to_numpy
from okapi.lib_types import Tensor
from okapi.tree import Tree


class _InvalidPredictionError(ValueError):
    """Raised when a candidate tree outputs invalid probabilities (nonfinite or out-of-range)."""


def _validate_labels(y_raw: np.ndarray, n_samples: int, n_classes: int) -> np.ndarray:
    y = np.asarray(y_raw)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    elif y.ndim != 1:
        raise ValueError(f"Expected 1D or [N, 1] label array, got shape {y.shape}")
    if len(y) != n_samples:
        raise ValueError(f"Label count ({len(y)}) does not match prediction count ({n_samples})")
    if not np.all(np.isfinite(y)):
        raise ValueError("Labels must be finite")
    if np.issubdtype(y.dtype, np.floating) and not np.all(np.equal(y, np.floor(y))):
        raise ValueError("Labels must be integer class indices")
    y_int = y.astype(np.int64)
    if np.any((y_int < 0) | (y_int >= n_classes)):
        raise ValueError(f"Labels must lie in [0, {n_classes - 1}], got min={y_int.min()}, max={y_int.max()}")
    return y_int


def row_brier_loss(prediction, gt) -> np.ndarray:
    """Return per-sample Brier loss vector ``[N]`` for binary ``[N, 1]`` or multiclass ``[N, C]``.

    Raises:
        ValueError: If predictions are nonfinite, binary probabilities are outside
            [0, 1], shapes disagree, or labels are out of range.
    """
    p = np.asarray(to_numpy(prediction), dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise _InvalidPredictionError("Predictions contain nonfinite values (NaN or Inf)")
    if p.ndim == 1:
        p = p[:, None]
    if p.ndim != 2:
        raise ValueError(f"Expected 1D or 2D predictions, got shape {p.shape}")
    if not p.size:
        raise ValueError("Predictions must be nonempty")
    n_samples = p.shape[0]
    n_classes = 2 if p.shape[1] == 1 else p.shape[1]
    y = _validate_labels(np.asarray(to_numpy(gt)), n_samples, n_classes)

    if p.shape[1] == 1:
        # Allow roundoff at the endpoints, but never reward invalid scores as perfect predictions.
        if np.any((p < -1e-12) | (p > 1.0 + 1e-12)):
            raise _InvalidPredictionError("Binary probabilities must lie in [0, 1]")
        pos = np.clip(p[:, 0], 0.0, 1.0)
        return 2.0 * (pos - y) ** 2

    if np.any(p < -1e-12):
        raise _InvalidPredictionError("Multiclass predictions must be nonnegative")
    p = np.maximum(p, 0.0)
    p_sum = p.sum(axis=1, keepdims=True)
    # Match scale_vector_to_sum_1: map finite zero-mass rows to uniform 1/C.
    safe_sum = np.where(p_sum == 0.0, 1.0, p_sum)
    p_norm = np.where(p_sum == 0.0, 1.0 / p.shape[1], p / safe_sum)
    onehot = np.eye(p.shape[1], dtype=np.float64)[y]
    return np.sum((p_norm - onehot) ** 2, axis=1)


def _distinct_models(tree: Tree) -> int:
    return len({node.id for node in tree.nodes.get("value_nodes", [])})


def _expected_sample_count(gt) -> int:
    y = to_numpy(gt)
    if y.ndim == 0 or y.shape[0] <= 0:
        raise ValueError(f"Ground truth tensor must be at least 1D and nonempty, got shape {y.shape}")
    return int(y.shape[0])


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

    Raises:
        ValueError: If no valid candidates exist, predictions are nonfinite, or a custom
            ``row_loss_fn`` returns an invalid vector.
    """
    if not trees:
        raise ValueError("Cannot select from an empty Pareto front")
    if se_factor < 0 or not np.isfinite(se_factor):
        raise ValueError("se_factor must be finite and nonnegative")
    if complexity_mode not in ("dof", "nodes"):
        raise ValueError(f"Unknown complexity_mode: {complexity_mode!r} (expected 'dof' or 'nodes')")

    expected_n = _expected_sample_count(gt)
    loss_fn = row_brier_loss if row_loss_fn is None else row_loss_fn
    valid_indices: list[int] = []
    valid_losses: list[np.ndarray] = []
    rejected_errors: list[str] = []

    for idx, tree in enumerate(trees):
        pred = tree.predict(clear_cache=True)
        pred_arr = np.asarray(to_numpy(pred), dtype=np.float64)
        if not np.all(np.isfinite(pred_arr)):
            rejected_errors.append(f"candidate {idx}: nonfinite predictions")
            continue
        if row_loss_fn is None:
            try:
                loss_arr = np.asarray(loss_fn(pred, gt), dtype=np.float64)
            except _InvalidPredictionError as exc:
                rejected_errors.append(f"candidate {idx}: {exc}")
                continue
        else:
            loss_arr = np.asarray(loss_fn(pred, gt), dtype=np.float64)
        if loss_arr.ndim != 1 or len(loss_arr) != expected_n or not np.all(np.isfinite(loss_arr)):
            raise ValueError(
                f"row_loss_fn must return a finite 1D array of length {expected_n}, "
                f"got shape {loss_arr.shape} (finite={bool(np.all(np.isfinite(loss_arr)))})"
            )
        valid_indices.append(idx)
        valid_losses.append(loss_arr)

    if not valid_indices:
        detail = "; ".join(rejected_errors) if rejected_errors else "no valid candidates"
        raise ValueError(f"All Pareto candidates produced invalid predictions or losses: {detail}")

    means = np.array([float(arr.mean()) for arr in valid_losses], dtype=np.float64)
    best_pos = int(np.argmin(means))
    best_idx = valid_indices[best_pos]
    best_losses = valid_losses[best_pos]
    n = len(best_losses)

    # Sort valid candidates from simplest to most complex.
    if complexity_mode == "dof":
        order = sorted(
            range(len(valid_indices)),
            key=lambda pos: (
                trees[valid_indices[pos]].total_complexity,
                trees[valid_indices[pos]].nodes_count,
                trees[valid_indices[pos]].param_count,
                _distinct_models(trees[valid_indices[pos]]),
                means[pos],
            ),
        )
    else:
        order = sorted(
            range(len(valid_indices)),
            key=lambda pos: (
                trees[valid_indices[pos]].nodes_count,
                _distinct_models(trees[valid_indices[pos]]),
                means[pos],
            ),
        )
    chosen_pos = best_pos
    chosen_se = 0.0
    for pos in order:
        if pos == best_pos:
            chosen_pos = pos
            chosen_se = 0.0
            break
        diff = valid_losses[pos] - best_losses
        mean_diff = float(diff.mean())
        se_diff = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        if mean_diff <= se_factor * se_diff + 1e-12:
            chosen_pos = pos
            chosen_se = se_diff
            break

    chosen_idx = valid_indices[chosen_pos]
    diagnostics = {
        "best_idx": best_idx,
        "best_nodes": trees[best_idx].nodes_count,
        "best_params": trees[best_idx].param_count,
        "best_complexity": trees[best_idx].total_complexity,
        "best_mean_loss": float(means[best_pos]),
        "chosen_idx": chosen_idx,
        "chosen_nodes": trees[chosen_idx].nodes_count,
        "chosen_params": trees[chosen_idx].param_count,
        "chosen_complexity": trees[chosen_idx].total_complexity,
        "chosen_mean_loss": float(means[chosen_pos]),
        "paired_se": chosen_se,
        "se_factor": float(se_factor),
        "complexity_mode": complexity_mode,
        "rejected_count": len(rejected_errors),
    }
    return trees[chosen_idx], diagnostics
