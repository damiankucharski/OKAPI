import numpy as np
import pytest

from okapi.prediction_pull import PredictionPullBrier


@pytest.mark.parametrize("classes", [2, 5])
@pytest.mark.parametrize("strength", [0, .25, 3.0])
def test_objective_matches_literal_full_brier_and_distance(classes, strength):
    rng = np.random.default_rng(46)
    ref = rng.dirichlet(np.ones(classes), size=19)
    p = rng.dirichlet(np.ones(classes), size=19)
    y = rng.integers(classes, size=19)
    loss = np.square(p - np.eye(classes)[y]).sum(1).mean()
    cost = np.square(p - ref).sum(1).mean()
    expected = 1 - (loss + strength * cost) / (2 * (1 + strength))
    options = [(ref, p)] if classes != 2 else [(ref, p), (ref[:, 1:], p[:, 1:]), (ref[:, 1], p[:, 1])]
    for a, candidate in options:
        obj = PredictionPullBrier(a, y, strength=strength)
        assert obj(candidate, y) == pytest.approx(expected, abs=1e-14)
        with pytest.raises(ValueError, match="Labels differ"):
            obj(candidate, np.roll(y, 1))


def test_invalid_labels_reference_and_strength():
    with pytest.raises(ValueError, match="integers"):
        PredictionPullBrier([.25], [.5], strength=1.)
    with pytest.raises(ValueError, match="finite probabilities"):
        PredictionPullBrier([[np.nan, 0.]], [1], strength=1.)
    with pytest.raises(ValueError, match="sum to one"):
        PredictionPullBrier([[.2, .1]], [1], strength=1.)
    with pytest.raises(ValueError, match="strength"):
        PredictionPullBrier([.5], [1], strength=-1.)
    objective = PredictionPullBrier([0., 1.], [1, 0], strength=.5)
    with pytest.raises(ValueError, match="same shape"):
        objective([.5], [1, 0])
