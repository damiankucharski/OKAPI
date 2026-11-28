import json

import numpy as np
import pytest

from okapi.environment_stability import environment_screen


def _mix():
    # Conditional predictions of the first provider are bit-for-bit identical
    # across sites. Only context frequencies vary; the second provider is stable.
    env = np.repeat([0, 1], [40, 80])
    ctx = np.concatenate([np.repeat([0, 1], [32, 8]), np.repeat([0, 1], [16, 64])])
    p = np.column_stack((np.where(ctx == 0, 0.125, 0.75), np.full(len(env), 0.25)))
    return p[:, :, None], np.zeros(len(env), dtype=int), env, ctx


def test_adjustment_removes_mixture_variation_for_stable_specialist():
    x, y, env, ctx = _mix()
    raw = environment_screen(x, y, env)
    assert raw["drop"] == 0
    assert raw == environment_screen(x, y, env, contexts=object())
    adjusted = environment_screen(x, y, env, contexts=ctx, mode="adjusted")
    assert adjusted["drop"] is None and adjusted["reason"] == "below_threshold"
    np.testing.assert_allclose(adjusted["scores"], 0, atol=1e-14)
    assert adjusted["cell_counts"] == [[32, 8], [16, 64]]
    assert adjusted["context_weights"] == [0.4, 0.6]
    expected = 0.4 * 2 * 0.125**2 + 0.6 * 2 * 0.75**2
    np.testing.assert_allclose(np.array(adjusted["environment_means"])[:, 0], expected)
    json.dumps(adjusted, allow_nan=False)


def test_multiclass_estimates_joint_standard_errors_and_max_over_all_sites():
    rng = np.random.default_rng(4001)
    env = np.repeat(["a", "b", "c"], [44, 44, 44])
    ctx = np.tile(np.repeat([0, 1], [8, 36]), 3)
    x = rng.dirichlet([1, 2, 1, 1], size=(len(env), 3))
    y = rng.integers(4, size=len(env))
    # Provider 2 reports the correct class only at site c.
    x[env == "c", 2] = np.eye(4)[y[env == "c"]]
    info = environment_screen(x, y, env, contexts=ctx, mode="adjusted", z=0.7)
    error = np.square(x - np.eye(4)[y, None, :]).sum(2)
    weights = np.array([8, 36]) / 44
    means, variances = [], []
    for site in ("a", "b", "c"):
        cells = [error[(env == site) & (ctx == c)] for c in (0, 1)]
        means.append(np.average([a.mean(0) for a in cells], axis=0, weights=weights))
        variances.append(sum(w**2 * np.var(a, axis=0, ddof=1) / len(a) for w, a in zip(weights, cells, strict=True)))
    expected = np.max([abs(means[i] - means[j]) - 0.7 * np.sqrt(variances[i] + variances[j]) for i, j in ((0, 1), (1, 2), (0, 2))], axis=0)
    np.testing.assert_allclose(info["scores"], expected)
    np.testing.assert_allclose(info["environment_se"], np.sqrt(variances))
    assert info["drop"] == 2


def test_provider_row_environments_and_class_relabeling_and_source_only_boundary():
    x, y, env, ctx = _mix()
    x[env == 1, 1, 0] = 0.95
    before = x.copy()
    answer = environment_screen(x, y, env, contexts=ctx, mode="adjusted")
    assert answer["drop"] == 1
    perm = np.random.default_rng(77).permutation(len(y))
    # Canonical two-class representation with class labels and provider order both reversed.
    p = np.concatenate((x, 1 - x), axis=2)
    swapped = environment_screen(p[perm, ::-1], (1 - y)[perm], (1 - env)[perm], contexts=(55 - ctx)[perm], mode="adjusted")
    np.testing.assert_allclose(swapped["scores"][::-1], answer["scores"], atol=1e-12, rtol=0)
    assert swapped["drop"] == 0
    np.testing.assert_array_equal(x, before)
    # The public API takes only source targets and observed source group IDs.
    with pytest.raises(TypeError):
        environment_screen(x, y, env, target_labels=1 - y)


def test_exact_ties_strict_threshold_and_uncertainty_abstain():
    x, y, env, _ = _mix()
    z = 0.0
    two = np.repeat(x[:, :1], 2, axis=1)
    tied = environment_screen(two, y, env, z=z)
    assert tied["reason"] == "tied_maximum" and tied["drop"] is None
    raw = environment_screen(x, y, env, z=z)
    same = environment_screen(x, y, env, z=z, threshold=raw["scores"][0])
    assert same["reason"] == "below_threshold" and same["drop"] is None
    uncertain = environment_screen(x, y, env, z=50.0)
    assert uncertain["drop"] is None


def test_insufficient_labels_context_coverage_and_raw_independence():
    x, y, env, ctx = _mix()
    dropped = np.flatnonzero((env == 0) & (ctx == 1))[0]
    keep = np.arange(len(y)) != dropped
    info = environment_screen(x[keep], y[keep], env[keep], contexts=ctx[keep], mode="adjusted")
    assert info["cell_counts"][0][1] == 7
    assert info["reason"] == "insufficient_cell_count" and info["scores"] == [None, None]
    for predicate, reason in [
        (environment_screen(x, y, None), "missing_environments"),
        (environment_screen(x, y, np.zeros(len(y))), "single_environment"),
        (environment_screen(x, y, np.where(env, np.nan, env)), "missing_environments"),
        (environment_screen(x, y, env, mode="adjusted"), "missing_contexts"),
        (environment_screen(x, y, env, contexts=env, mode="adjusted"), "insufficient_cell_count"),
        (environment_screen(x[:, :1], y, env), "single_provider"),
        (environment_screen(x[:3], y[:3], [0, 1, 1]), "insufficient_cell_count"),
    ]:
        assert predicate["drop"] is None and predicate["reason"] == reason
        json.dumps(predicate, allow_nan=False)


@pytest.mark.parametrize("kwargs", [{"mode": "foo"}, {"z": 1j}, {"z": float("nan")}, {"threshold": -0.1}, {"min_cell": 1}, {"min_cell": 1.5}])
def test_invalid_configuration(kwargs):
    x, y, env, _ = _mix()
    with pytest.raises(ValueError):
        environment_screen(x, y, env, **kwargs)


def test_invalid_row_alignment_missing_target_and_probabilities():
    x, y, env, _ = _mix()
    with pytest.raises(ValueError):
        environment_screen(x, y, env[:-1])
    with pytest.raises(ValueError):
        environment_screen(x, y, env, contexts=[1], mode="adjusted")
    invalid = np.where(np.arange(len(y)) == 0, np.nan, y)
    with pytest.raises(ValueError):
        environment_screen(x, invalid, env)
    with pytest.raises(ValueError):
        environment_screen(np.concatenate([x, x], axis=2), y, env)
