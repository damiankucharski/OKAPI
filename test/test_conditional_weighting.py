import json

import numpy as np
import pytest

from okapi.case_mix import case_mix_weights
from okapi.conditional_weighting import _halves, conditional_case_mix_weights
from okapi.environment_stability import environment_screen


def _bank(table):
    env, ctx = zip(*[(f"site-{e}", f"ctx-{c}") for e, row in enumerate(table) for c, count in enumerate(row) for _ in range(count)], strict=True)
    e, c = np.asarray(env), np.asarray(ctx)
    # Only the first provider changes performance across environments.
    p = np.column_stack((np.where(e == "site-0", 0.05, 0.95), np.full(len(e), 0.5)))[:, :, None]
    return p, np.zeros(len(e), dtype=int), e, c


@pytest.mark.parametrize(
    ("table", "action"),
    [
        ([[32, 16], [16, 32]], "full"),
        ([[64, 8], [8, 64]], "cap2"),
        (np.full((5, 5), 8) + np.eye(5, dtype=int) * 72, "native"),
    ],
)
def test_guarded_choice_and_interpolation(table, action):
    x, y, e, c = _bank(table)
    w, trace = conditional_case_mix_weights(x, y, e, c, mode="replicated", seed=19)
    assert trace["action"] == action and trace["gate_active"] and trace["gate_provider"] == 0
    assert trace["replication"]["reason"] == "replicated"
    assert trace["replication"]["half_providers"] == [0, 0]
    expected = np.ones(len(x)) if action == "native" else case_mix_weights(e, c, cap=2 if action == "cap2" else None)[0]
    np.testing.assert_array_equal(w, expected)
    half, trace_half = conditional_case_mix_weights(x, y, e, c, mode="replicated", strength=0.5, seed=19)
    np.testing.assert_array_equal(half, 0.5 + 0.5 * expected)
    assert trace_half["effective_n"] == pytest.approx(half.sum() ** 2 / (half @ half))
    zero, trace_zero = conditional_case_mix_weights(x, y, e, c, mode="replicated", strength=0, seed=19)
    np.testing.assert_array_equal(zero, np.ones(len(x)))
    assert trace_zero["gate_active"] and trace_zero["action"] == "native"
    json.dumps(trace, allow_nan=False)


def test_raw_gate_can_respond_to_case_mix_alone():
    x, y, e, c = _bank([[72, 8], [8, 72]])
    x[:, 0, 0] = np.where(c == "ctx-0", 0.1, 0.8)
    raw, tr = conditional_case_mix_weights(x, y, e, c, mode="raw")
    assert tr["gate_active"] and not np.all(raw == 1)
    for method in ("single", "replicated"):
        adj, tr = conditional_case_mix_weights(x, y, e, c, mode=method)
        assert not tr["gate_active"] and tr["gate_provider"] is None and tr["reason"] == "below_threshold"
        np.testing.assert_array_equal(adj, np.ones(len(x)))


def test_same_provider_in_both_halves_can_reverse_on_same_named_environment_pair():
    x, y, e, c = _bank([[64, 64]] * 3)
    # Change first occurrence of the sites independently in each half.
    perm = np.random.default_rng(5).permutation(len(y))
    x, y, e, c = x[perm], y[perm], e[perm], c[perm]
    parts = _halves(np.arange(len(x)), e, c, seed=7)
    pair_losses = np.array([[0.9, 0.2, 0.3], [0.4, 0.6, 0.9]])
    for h, part in enumerate(parts):
        for env in range(3):
            x[part[e[part] == f"site-{env}"], 0, 0] = np.sqrt(pair_losses[h, env] / 2)
    w, trace = conditional_case_mix_weights(x, y, e, c, mode="replicated", seed=7)
    rep = trace["replication"]
    assert trace["gate_provider"] == 0 and not trace["gate_active"]
    assert rep["half_providers"] == [0, 0]
    assert rep["reason"] == trace["reason"] == "direction_not_replicated"
    a, b = [int(k.split("-")[1]) for k in rep["environment_pair"]]
    assert {a, b} == {0, 1}
    np.testing.assert_allclose(rep["half_differences"], pair_losses[:, a] - pair_losses[:, b])
    np.testing.assert_array_equal(w, np.ones(len(x)))


def test_full_flag_with_different_half_winner_abstains():
    x, y, e, c = _bank([[32, 16], [16, 32]])
    parts = _halves(np.arange(len(x)), e, c, seed=5)
    x[parts[0], 0, 0] = np.where(e[parts[0]] == "site-0", 0.05, 0.95)
    x[parts[1], 0, 0] = np.where(e[parts[1]] == "site-0", 0.05, 0.55)
    x[parts[1], 1, 0] = np.where(e[parts[1]] == "site-0", 0.05, 0.85)
    w, tr = conditional_case_mix_weights(x, y, e, c, mode="replicated", seed=5)
    assert tr["gate_provider"] == 0 and tr["replication"]["half_providers"] == [0, 1]
    assert tr["reason"] == "provider_not_replicated" and tr["action"] == "native"
    np.testing.assert_array_equal(w, np.ones(len(x)))


def test_diagnostic_subset_masks_labels_but_weight_estimation_keeps_all_rows():
    x, y, e, c = _bank([[64, 16], [24, 48]])
    subset = np.arange(0, len(y), 2)
    mask = np.isin(np.arange(len(y)), subset)
    w, tr = conditional_case_mix_weights(x, y, e, c, mode="single", diagnostic_indices=subset[::-1])
    standalone = environment_screen(x[subset], y[subset], e[subset], contexts=c[subset], mode="adjusted")
    assert tr["full_screen"]["scores"] == standalone["scores"] and tr["n_diagnostic"] == mask.sum()
    outside = y.copy()
    outside[~mask] = 1
    other, again = conditional_case_mix_weights(x, outside, e, c, diagnostic_indices=mask)
    np.testing.assert_array_equal(other, w)
    assert tr == again and len(w) == len(x)
    # Modify only covariates beyond the diagnostic subset. The full-source ratios change.
    changed = c.copy()
    changed[~mask] = "ctx-0"
    new, detail = conditional_case_mix_weights(x, y, e, changed, diagnostic_indices=mask)
    assert detail["full_screen"] == tr["full_screen"] and not np.allclose(new, w)


def test_stratified_halves_balance_each_cell_and_omit_other_rows():
    x, y, e, c = _bank([[17, 9], [11, 15]])
    idx = np.arange(len(y))[::-1][::2]
    parts = _halves(np.sort(idx), e, c, seed=114)
    assert not np.intersect1d(*parts).size
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.sort(idx))
    for env in set(e):
        for ctx in set(c):
            counts = [np.count_nonzero((e[g] == env) & (c[g] == ctx)) for g in parts]
            assert abs(counts[0] - counts[1]) <= 1
    assert abs(len(parts[0]) - len(parts[1])) <= 1
    for a, b in zip(parts, _halves(np.sort(idx), e, c, seed=114), strict=True):
        np.testing.assert_array_equal(a, b)


def test_sparse_cells_missing_groups_and_empty_gate_are_safe():
    x, y, e, c = _bank([[32, 6], [10, 32]])
    for kwargs in ({}, {"diagnostic_indices": []}):
        w, tr = conditional_case_mix_weights(x, y, e, c, **kwargs)
        np.testing.assert_array_equal(w, np.ones(len(y)))
        assert not tr["gate_active"]
    w, tr = conditional_case_mix_weights(x, y, e, None, mode="raw")
    assert tr["gate_active"] and tr["action"] == "native" and tr["reason"] == "missing_contexts"
    np.testing.assert_array_equal(w, np.ones(len(y)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "loose"},
        {"strength": 1.5},
        {"strength": float("nan")},
        {"seed": -1},
        {"diagnostic_indices": [-1]},
        {"diagnostic_indices": [1, 1]},
        {"diagnostic_indices": [0.1]},
        {"diagnostic_indices": [800]},
        {"diagnostic_indices": [True]},
    ],
)
def test_invalid_options(kwargs):
    x, y, e, c = _bank([[8, 8], [8, 8]])
    with pytest.raises(ValueError):
        conditional_case_mix_weights(x, y, e, c, **kwargs)


def test_multiclass_permutations_keep_the_same_decision_and_all_provider_columns():
    _, y, e, c = _bank([[32, 12], [12, 32]])
    y = np.arange(len(y)) % 3
    x = np.full((len(y), 3, 3), 1 / 3)
    correct = np.where(e == "site-0", 0.9, 0.1)
    x[:, 1, :] = (1 - correct[:, None]) / 2
    x[np.arange(len(y)), 1, y] = correct
    w, info = conditional_case_mix_weights(x, y, e, c, mode="replicated", seed=31)
    # Provider 1 becomes provider 0; the class permutation includes the labels.
    order = [2, 0, 1]
    permuted = x[:, [1, 2, 0]][:, :, order]
    other, relabeled = conditional_case_mix_weights(permuted, np.argsort(order)[y], e, c, mode="replicated", seed=31)
    assert info["gate_provider"] == 1 and relabeled["gate_provider"] == 0
    assert info["gate_active"] and relabeled["gate_active"]
    np.testing.assert_array_equal(w, other)
    assert len(info["full_screen"]["scores"]) == x.shape[1]
