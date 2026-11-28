"""Score one fusion candidate by its paired loss gains across four fixed fit folds."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


def assign_group_folds(groups, *, group_seed: int) -> np.ndarray:
    """Assign every row of a group to the same fold, returning row-aligned IDs 0–3.

    Shuffle the sorted unique group IDs with NumPy default_rng(group_seed).
    Assign them in shuffled order to folds 0, 1, 2, 3, 0, ... . The numbers
    of groups differ by at most one. Row counts may differ for unequal groups.
    Changing row order only reorders the returned assignments. A non-order-
    preserving renaming of groups can change their partition for a fixed seed.
    """
    if isinstance(group_seed, (bool, np.bool_)) or not isinstance(group_seed, Integral) or group_seed < 0:
        raise ValueError("group_seed must be a nonnegative integer")
    ids = np.asarray(groups)
    if ids.ndim != 1 or not len(ids):
        raise ValueError("groups must be a nonempty vector of group identifiers")
    if ids.dtype.kind == "O":
        # For example, pandas may return a string column as an object array.
        if not (
            all(isinstance(g, str) for g in ids) or all(isinstance(g, bytes) for g in ids) or all(isinstance(g, Real) and np.isfinite(g) for g in ids)
        ):
            raise ValueError("groups must contain finite numeric or homogeneous string identifiers")
    elif ids.dtype.kind not in "iufSU" or (ids.dtype.kind == "f" and not np.isfinite(ids).all()):
        raise ValueError("groups must contain finite numeric or string identifiers")

    unique, inverse = np.unique(ids, return_inverse=True)
    if len(unique) < 4:
        raise ValueError("Four nonempty folds require at least four distinct groups")
    shuffled = np.random.default_rng(group_seed).permutation(len(unique))
    by_group = np.empty(len(unique), dtype=np.int64)
    by_group[shuffled] = np.arange(len(unique)) % 4
    return by_group[inverse]


@dataclass(frozen=True)
class FoldGainScore:
    """Loss reductions are positive for improvements. fitness is higher-is-better."""

    fold_gains: tuple[float, float, float, float]
    pooled_gain: float
    robust_gain: float
    fitness: float

    @property
    def joint_gain(self) -> float:
        """The smaller of the three-fold gain and the full-sample gain."""
        return min(self.robust_gain, self.pooled_gain)

    @property
    def supports_replacement(self) -> bool:
        """Both unrounded gains strictly improve on the anchor."""
        return self.robust_gain > 0.0 and self.pooled_gain > 0.0


def _loss_vector(losses, n, name):
    a = np.asarray(losses)
    if a.shape != (n,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite real vector with one entry per fit row")
    return np.asarray(a, dtype=np.float64)


class FoldGain:
    """Evaluate candidates against one fixed anchor with row-decomposable losses.

    Construct once per fit block. Every candidate is scored on those same rows,
    including the same group partition. Each fold uses the ordinary mean of
    anchor loss minus candidate loss over its rows. robust_gain is the gain
    reached in at least three folds (the second smallest). pooled_gain gives
    every original row equal weight, regardless of group or fold size.

    With class-summed Brier losses the native scalar is
    1 - 0.5 * (pooled_anchor_loss - robust_gain), without clipping.
    """

    def __init__(self, anchor_row_losses, groups, *, group_seed: int):
        self._fold_ids = assign_group_folds(groups, group_seed=group_seed)
        self._fold_ids.setflags(write=False)
        self._anchor = _loss_vector(anchor_row_losses, len(self._fold_ids), "anchor_row_losses").copy()
        self._grouped_row_counts = np.bincount(self._fold_ids, minlength=4)
        self._anchor_mean = float(np.mean(self._anchor))
        if not np.isfinite(self._anchor_mean):
            raise ValueError("The pooled anchor loss must be finite")

    @property
    def anchor_mean(self) -> float:
        return self._anchor_mean

    @property
    def fold_ids(self) -> np.ndarray:
        """Read-only row assignments, in the original fit order."""
        return self._fold_ids.view()

    def joint_fitness(self, result: FoldGainScore) -> float:
        """Score a result from this criterion for breeding using its joint gain.

        Values are continuous across zero gain, use native Brier-fitness units,
        and are not clipped. Final replacement eligibility is read separately
        from result.supports_replacement before any caller-defined reranking.
        """
        return 1.0 - 0.5 * (self._anchor_mean - result.joint_gain)

    def score(self, candidate_row_losses) -> FoldGainScore:
        candidate = _loss_vector(candidate_row_losses, len(self._anchor), "candidate_row_losses")
        gains = self._anchor - candidate
        fold_gains = np.bincount(self._fold_ids, weights=gains, minlength=4) / self._grouped_row_counts
        pooled = float(np.mean(gains))
        robust = float(np.sort(fold_gains)[1])
        fitness = 1.0 - 0.5 * (self._anchor_mean - robust)
        if not np.isfinite(fold_gains).all() or not np.isfinite(pooled) or not np.isfinite(fitness):
            raise ValueError("Computed loss gains and fitness must be finite")
        return FoldGainScore(tuple(map(float, fold_gains)), pooled, robust, fitness)
