import json

import numpy as np
import pytest

from okapi.provider_use import provider_use_evidence


def _router_bank(half=40):
    row = np.tile(np.arange(half), 2)
    fold_ids = np.repeat(["a", "b"], half)
    y = row % 2
    high = row >= half // 2
    flag = np.where(high, 0.9, 0.1)
    good = np.where(y, 0.875, 0.125)
    left = np.where(high, 1 - good, good)
    right = 1 - left
    return np.stack((flag, left, right), 1)[:, :, None], y, fold_ids


def test_nonpredictive_router_is_used_on_heldout_rows():
    x, y, fold = _router_bank()
    info = provider_use_evidence(x, y, 0, fold_ids=fold)
    assert info["direct_gain"] == pytest.approx(-0.32)
    assert info["routing_gain"] == pytest.approx(0.75)
    assert info["positive_routing_gain"] == info["routing_gain"]
    for row in info["folds"]:
        rule = row["rule"]
        assert (rule["coordinate"], rule["fixed_provider"], rule["low_provider"], rule["high_provider"]) == (1, 1, 1, 2)
        assert rule["threshold"] == 0.5 and rule["train_side_rows"] == [20, 20]
        assert row["held_side_rows"] == [20, 20]
    json.dumps(info, allow_nan=False)


def test_fold_decisions_ignore_held_labels_and_use_train_prevalence():
    x, y, fold = _router_bank()
    held = fold == "a"
    orig = provider_use_evidence(x, y, 0, fold_ids=fold)
    labels = y.copy()
    labels[held] = 1 - y[held]
    alt = provider_use_evidence(x, labels, 0, fold_ids=fold)
    first, changed = orig["folds"][0], alt["folds"][0]
    assert first["rule"] == changed["rule"]
    assert first["train_prevalence"] == changed["train_prevalence"]
    assert changed["routing_gain"] == -first["routing_gain"]
    assert alt["routing_gain"] < 0 and alt["positive_routing_gain"] == 0
    # A new class may be missing on training rows. Its probability under the prior is exactly zero.
    labels[~held] = 0
    shifted = provider_use_evidence(x, labels, 0, fold_ids=fold)["folds"][0]
    assert shifted["train_prevalence"] == [1.0, 0.0]
    forecasts = x[held, 0, 0]
    expected = 2 * np.mean(labels[held] ** 2 - (forecasts - labels[held]) ** 2)
    assert shifted["direct_gain"] == pytest.approx(expected)


def test_multiclass_coordinate_selection_excludes_candidate_and_breaks_ties_by_order():
    rows = 96
    fold = np.repeat([0, 1], rows // 2)
    positions = np.tile(np.arange(rows // 2), 2)
    high = positions % 2 == 1
    y = positions % 3
    p = np.zeros((rows, 3, 3))
    # Coordinate 0 is constant. Coordinates 1 and 2 separate the same groups in reverse order.
    p[:, 0, :] = np.where(high[:, None], [0.25, 0.25, 0.5], [0.25, 0.5, 0.25])
    good = np.eye(3)[y]
    bad = np.roll(good, 1, axis=1)
    p[:, 1, :] = np.where(high[:, None], good, bad)
    p[:, 2, :] = np.where(high[:, None], bad, good)
    info = provider_use_evidence(p, y, 0, fold_ids=fold)
    assert info["routing_gain"] == 1
    for details in info["folds"]:
        rule = details["rule"]
        assert (rule["coordinate"], rule["fixed_provider"], rule["low_provider"], rule["high_provider"]) == (1, 1, 1, 2)


def test_minimum_training_side_support_and_single_provider():
    x, y, fold = _router_bank(half=14)
    sparse = provider_use_evidence(x, y, 0, fold_ids=fold)
    assert sparse["routing_gain"] == 0
    assert all(row["rule"]["reason"] == "insufficient_training_support" for row in sparse["folds"])
    x, y, fold = _router_bank(half=16)
    info = provider_use_evidence(x, y, 0, fold_ids=fold)
    assert info["routing_gain"] > 0
    only = provider_use_evidence(x[:, :1], y, 0, fold_ids=fold)
    assert only["routing_gain"] is None and only["direct_gain"] == info["direct_gain"]
    pair = provider_use_evidence(x[:, :2], y, 0, fold_ids=fold)
    assert pair["routing_gain"] == 0
    assert pair["folds"][0]["rule"]["reason"] == "single_alternative"


def test_group_folds_and_unequal_row_weights():
    x, y, fold = _router_bank()
    # Three rows per group, explicit sides unaffected by a row reorder.
    repeats = np.where(fold == "a", 3, 1)
    expanded = provider_use_evidence(np.repeat(x, repeats, 0), np.repeat(y, repeats), 0, fold_ids=np.repeat(fold, repeats))
    assert [r["held_rows"] for r in expanded["folds"]] == [120, 40]
    total = sum(r["routing_gain"] * r["held_rows"] for r in expanded["folds"]) / 160
    assert expanded["routing_gain"] == pytest.approx(total)
    rng = np.random.default_rng(117)
    order = rng.permutation(len(y))
    a = provider_use_evidence(x[order], y[order], 0, fold_ids=fold[order])
    canonical = np.concatenate([1 - x, x], axis=2)
    b = provider_use_evidence(canonical, y, 0, fold_ids=fold, seed=1113)
    np.testing.assert_allclose([a["direct_gain"], a["routing_gain"]], [b["direct_gain"], b["routing_gain"]])
    assert provider_use_evidence(x, y, 0, seed=4) == provider_use_evidence(x, y, 0, seed=4)
    with pytest.raises(TypeError):
        provider_use_evidence(x, y, 0, test_labels=y)


@pytest.mark.parametrize("provider", [-1, 3, True, 0.0])
def test_bad_provider(provider):
    x, y, _ = _router_bank()
    with pytest.raises(ValueError):
        provider_use_evidence(x, y, provider)


@pytest.mark.parametrize("kwargs", [{"seed": -1}, {"fold_ids": [0]}, {"fold_ids": [0] * 80}, {"fold_ids": np.repeat([0, 1, 2, 3], 20)}])
def test_bad_partition(kwargs):
    x, y, _ = _router_bank()
    with pytest.raises(ValueError):
        provider_use_evidence(x, y, 0, **kwargs)
