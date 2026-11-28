"""Estimate a provider's direct predictive value and its use as a routing signal."""

from numbers import Integral

import numpy as np

from okapi.paired_fitness import _group_index
from okapi.pool_diagnostics import _training_inputs


def _folds(rows, fold_ids, seed):
    if rows < 2:
        raise ValueError("Two-fold evidence requires at least two source rows")
    if isinstance(seed, (np.bool_, bool)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if fold_ids is not None:
        folds, counts = _group_index(fold_ids, rows)
        if len(counts) != 2:
            raise ValueError("Supply one of exactly two preassigned fold IDs per row")
        return folds
    order = np.random.default_rng(seed).permutation(rows)
    folds = np.empty(rows, dtype=np.intp)
    folds[order] = np.arange(rows) % 2
    return folds


def _gate_fit(features, losses, others, coordinates):
    """Fit all routing choices from this fold's training forecasts and row losses."""
    baseline = int(others[np.argmin(losses[:, others].mean(axis=0))])
    rule = {"fixed_provider": baseline, "coordinate": None, "threshold": None, "low_provider": None, "high_provider": None, "train_side_rows": None}
    if len(others) == 1:
        return {**rule, "reason": "single_alternative"}
    best_sum = np.inf
    for c in coordinates:
        threshold = float(np.median(features[:, c]))
        low = features[:, c] <= threshold
        n_low = int(low.sum())
        if min(n_low, len(low) - n_low) < 8:
            continue
        low_losses = losses[low][:, others].sum(axis=0)
        high_losses = losses[~low][:, others].sum(axis=0)
        i, j = np.argmin(low_losses), np.argmin(high_losses)
        total = low_losses[i] + high_losses[j]
        if total < best_sum:
            best_sum = total
            rule.update(
                coordinate=int(c),
                threshold=threshold,
                low_provider=int(others[i]),
                high_provider=int(others[j]),
                train_side_rows=[n_low, len(low) - n_low],
            )
    return {**rule, "reason": "fitted" if rule["coordinate"] is not None else "insufficient_training_support"}


def provider_use_evidence(x, y, provider, *, fold_ids=None, seed=0):
    """Estimate signed full-class Brier improvements on two held-out source folds.

    Direct gain compares the supplied provider with a predictor of the training
    fold's class prevalence. Routing gain compares the best fixed *other* provider
    on the training fold with a gate that chooses between other providers. Binary
    gates threshold the positive-class probability. Multiclass gates choose the
    class coordinate with the lowest training Brier. Each gate splits at the
    training median (low includes equality) and needs eight training rows on both
    sides. Otherwise the fixed other provider also serves as the router.

    Tied providers keep their input order. Tied gate fits keep the first class coordinate.
    Fold decisions use only their training rows. Report gains as the row-weighted
    mean of held-out paired loss differences. With one provider, routing has no
    comparator and its gain is None. Supply an explicit two-fold allocation to keep
    repeated rows of a group together. Omitted fold IDs give seeded shuffled rows.
    The function returns JSON-compatible evidence and never changes the input bank.
    """
    x, target = _training_inputs(x, y)
    rows, providers, classes = x.shape
    if isinstance(provider, (bool, np.bool_)) or not isinstance(provider, Integral) or not 0 <= provider < providers:
        raise ValueError("provider must index the provider axis")
    idx = int(provider)
    fold = _folds(rows, fold_ids, seed)
    others = np.delete(np.arange(providers), idx)
    coordinates = (1,) if classes == 2 else range(classes)
    losses = np.square(x - target[:, None, :]).sum(axis=2)
    direct = np.empty(rows)
    routing = np.zeros(rows)
    details = []
    for k in range(2):
        held = fold == k
        train = ~held
        prevalence = target[train].mean(axis=0)
        prior_loss = np.square(prevalence - target[held]).sum(axis=1)
        direct[held] = prior_loss - losses[held, idx]
        summary = {
            "fold": k,
            "train_rows": int(train.sum()),
            "held_rows": int(held.sum()),
            "train_prevalence": prevalence.tolist(),
            "direct_gain": float(direct[held].mean()),
        }
        if len(others):
            rule = _gate_fit(x[train, idx], losses[train], others, coordinates)
            held_sides = None
            if rule["coordinate"] is not None:
                low = x[held, idx, rule["coordinate"]] <= rule["threshold"]
                selected = np.where(low, rule["low_provider"], rule["high_provider"])
                held_losses = losses[held]
                routing[held] = held_losses[:, rule["fixed_provider"]] - held_losses[np.arange(len(low)), selected]
                held_sides = [int(low.sum()), int((~low).sum())]
            summary.update(rule=rule, held_side_rows=held_sides, routing_gain=float(routing[held].mean()))
        else:
            summary.update(rule={"reason": "no_other_provider"}, held_side_rows=None, routing_gain=None)
        details.append(summary)
    gain = float(routing.mean()) if len(others) else None
    return {
        "provider": idx,
        "direct_gain": float(direct.mean()),
        "routing_gain": gain,
        "positive_routing_gain": None if gain is None else max(0.0, gain),
        "folds": details,
    }
