import json

import numpy as np
import pytest

from okapi.configuration import POOL_FEATURES, fit_configuration_policy, recommend


def features(values):
    return [dict.fromkeys(POOL_FEATURES, float(v)) for v in values]


def test_cost_sensitive_rule_is_json_compatible_and_explains_ties():
    values = np.arange(10)
    risks = {"simple": [0] * 4 + [3] * 6, "flexible": [1] * 4 + [0] * 6}
    policy = fit_configuration_policy(features(values), risks, list(map(str, values)))
    assert policy == json.loads(json.dumps(policy))
    assert policy["tree"]["feature"] == POOL_FEATURES[0]
    assert policy["tree"]["threshold"] == 3.5
    low, high = (recommend(f, policy) for f in features([3.5, 4]))
    assert low["action"] == "simple" and low["path"][0]["direction"] == "left"
    assert high["action"] == "flexible" and high["path"][0]["direction"] == "right"


def test_family_balance_and_tied_terminal_actions():
    families = ["a"] * 10 + ["b", "c"]
    policy = fit_configuration_policy(
        features(range(12)),
        {"a": [0.0] * 10 + [1, 1], "b": [1.0] * 10 + [0, 0]},
        families,
    )
    assert policy["tree"]["action"] == "b"
    assert not recommend(features([5])[0], policy)["path"]
    ties = fit_configuration_policy(features([0, 1]), {"first": [0, 1], "second": [0, 1]}, ["a", "b"])
    assert ties["tree"]["action"] == "first"


def test_reject_misaligned_losses_and_missing_inputs():
    with pytest.raises(ValueError, match="shapes"):
        fit_configuration_policy(features([0, 1]), {"x": [1]}, ["a", "b"])
    with pytest.raises(ValueError, match="finite"):
        fit_configuration_policy(features([0, np.nan]), {"x": [0, 1]}, ["a", "b"])
    with pytest.raises(ValueError, match="known pool feature"):
        recommend({}, {"schema_version": 1, "tree": {"feature": POOL_FEATURES[0], "threshold": 0}, "actions": []})


def test_source_entry_point_matches_explicit_fingerprint():
    from okapi.configuration import recommend_for_pool
    from okapi.pool_diagnostics import pool_fingerprint

    rng = np.random.default_rng(123)
    x = rng.dirichlet([1.0, 1.0], size=(40, 3))
    y = rng.integers(0, 2, len(x))
    policy = fit_configuration_policy(
        features(np.arange(10) / 20),
        {"simple": [0] * 4 + [3] * 6, "flexible": [1] * 4 + [0] * 6},
        list(map(str, range(10))),
    )
    output = recommend_for_pool(x, y, policy, groups=np.repeat(np.arange(10), 4))
    assert output == recommend(pool_fingerprint(x, y, groups=np.repeat(np.arange(10), 4)), policy)


def test_known_large_loss_is_used_instead_of_counting_wins():
    # Three tiny advantages do not offset one very costly failure.
    p = fit_configuration_policy(
        features([0, 0, 0, 0]),
        {"risky": [0, 0, 0, 0.9], "stable": [0.1, 0.1, 0.1, 0]},
        list("abcd"),
    )
    assert p["tree"]["action"] == "stable"
