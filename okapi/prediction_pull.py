"""Training Brier objective with a squared-distance penalty to a fixed probability forecast."""

from numbers import Real

import numpy as np

from okapi.paired_fitness import _as_array


def _probability_matrix(prediction):
    p = _as_array(prediction)
    if p.ndim == 1:
        p = p[:, None]
    if p.ndim != 2 or not p.size or p.dtype.kind not in "iuf":
        raise ValueError("Supply a nonempty real-valued probability matrix")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Forecasts must contain finite probabilities")
    if p.shape[1] > 1 and not np.allclose(p.sum(1), 1, rtol=0, atol=1e-6):
        raise ValueError("Multiclass probabilities must sum to one")
    return p.astype(np.float64, copy=False)


class PredictionPullBrier:
    """Score native forecasts with a fit-only reference and a nonnegative strength.

    Return 1 - (Brier + strength * squared distance)/(2 * (1 + strength)).
    Brier and distance sum over all classes, including both binary classes.
    Supply class-index labels and either a single binary probability channel
    or a normalized full-class matrix. Bind a new instance for each fit.
    A selected tree can predict independently of the reference.
    """

    def __init__(self, reference, labels, *, strength):
        if isinstance(strength, (bool, np.bool_)) or not isinstance(strength, Real) or not np.isfinite(strength) or strength < 0:
            raise ValueError("strength must be finite and nonnegative")
        reference = _probability_matrix(reference)
        self._labels = _as_array(labels).copy()
        y = self._labels.reshape(-1)
        n, channels = reference.shape
        if self._labels.shape not in {(n,), (n, 1)} or y.dtype.kind not in "iuf":
            raise ValueError("Supply one class index per reference row")
        classes = 2 if channels == 1 else channels
        if not np.isfinite(y).all() or np.any((y < 0) | (y >= classes)) or np.any(y != np.floor(y)):
            raise ValueError("Class indices must be integers within the probability matrix")
        self.strength = float(strength)
        target = y[:, None] if channels == 1 else np.eye(classes)[y.astype(int)]
        # Completing the square costs just one distance evaluation per program.
        data_weight = 1 / (1 + self.strength)
        reference_weight = self.strength * data_weight
        self._target = data_weight * target + reference_weight * reference
        self._half_class_factor = 1.0 if channels == 1 else 0.5
        self._offset = data_weight * reference_weight * self._half_class_factor * np.square(target - reference).sum(1).mean()

    def __call__(self, prediction, labels):
        if not np.array_equal(_as_array(labels), self._labels):
            raise ValueError("Labels differ from the bound fit rows or order")
        p = _probability_matrix(prediction)
        if p.shape != self._target.shape:
            raise ValueError("Candidate and reference probability matrices must have the same shape")
        score = 1 - self._offset - self._half_class_factor * np.square(p - self._target).sum(1).mean()
        return float(np.clip(score, 0.0, 1.0))
