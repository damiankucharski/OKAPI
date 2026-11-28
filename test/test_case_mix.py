import json

import numpy as np
import pytest

from okapi.case_mix import case_mix_weights


def _table():
    e = np.repeat(["west", "east"], [50, 50])
    c = np.concatenate([np.repeat(["A", "B"], [40, 10]), np.repeat(["A", "B"], [5, 45])])
    return e, c


def test_marginal_totals_and_analytical_density_ratios():
    e, c = _table()
    before = (e.copy(), c.copy())
    w, info = case_mix_weights(e, c)
    expected = np.repeat([22.5 / 40, 27.5 / 10, 22.5 / 5, 27.5 / 45], [40, 10, 5, 45])
    np.testing.assert_allclose(w, expected, rtol=0, atol=1e-14)
    for site in ("west", "east"):
        site_rows = e == site
        assert w[site_rows].sum() == pytest.approx(np.sum(site_rows))
        assert w[site_rows & (c == "A")].sum() / w[site_rows].sum() == pytest.approx(0.45)
    assert info["environment_ids"] == ["west", "east"] and info["context_ids"] == ["A", "B"]
    assert info["cell_counts"] == [[0, 0, 40], [0, 1, 10], [1, 0, 5], [1, 1, 45]]
    assert info["reason"] == "weighted" and info["overlap"] and info["missing_cells"] == 0
    assert info["raw_max"] == info["final_max"] == 4.5
    assert info["effective_n"] == pytest.approx(10000 / np.sum(expected**2))
    np.testing.assert_array_equal(e, before[0])
    np.testing.assert_array_equal(c, before[1])
    json.dumps(info, allow_nan=False)


def test_cap_precedes_normalization_and_unequal_environment_sizes():
    e, c = _table()
    idx = np.repeat(np.arange(len(e)), np.where(e == "east", 2, 1))
    e, c = e[idx], c[idx]
    raw, info = case_mix_weights(e, c)
    capped, report = case_mix_weights(e, c, cap=1.5)
    expected = np.minimum(raw, 1.5)
    expected /= expected.mean()
    np.testing.assert_allclose(capped, expected)
    assert report["raw_max"] == pytest.approx(info["raw_max"])
    assert report["final_max"] == pytest.approx(expected.max())
    assert report["clipped_rows"] == np.sum(raw > 1.5)
    assert capped.mean() == pytest.approx(1) and capped.max() > 1.5
    assert info["effective_n"] < report["effective_n"] < len(raw)


def test_permutation_ids_and_label_free_api():
    e, c = _table()
    order = np.random.default_rng(334).permutation(len(e))
    w, _ = case_mix_weights(e, c, cap=2)
    other, details = case_mix_weights(np.where(e[order] == "east", 12, -7), np.where(c[order] == "A", 22, 9), cap=2)
    np.testing.assert_allclose(other, w[order], rtol=0, atol=2e-15)
    assert details["n_rows"] == len(e)
    with pytest.raises(TypeError):
        case_mix_weights(e, c, target_labels=np.zeros(len(e)))


@pytest.mark.parametrize(
    ("env", "ctx", "options", "reason"),
    [
        ([0, 0, 1, 1], [2, 2, 3, 3], {"min_cell": 1}, "missing_overlap"),
        ([0, 0, 1, 1], [2, 3, 2, 3], {}, "insufficient_cell_count"),
        ([0] * 6, [0, 0, 0, 1, 1, 1], {}, "single_environment"),
        ([0, 1] * 3, ["all"] * 6, {}, "single_context"),
        (None, [2, 3, 2, 3], {}, "missing_environments"),
        ([0, 1, 0, 1], None, {}, "missing_contexts"),
        ([None, 1, 1, 1], [1, 2, 1, 2], {}, "missing_environments"),
        ([0, 1, 0, 1], [1, 2, np.nan, 1], {}, "missing_contexts"),
        ([0, 1, 0, 1], [1, "", 2, 3], {}, "missing_contexts"),
    ],
)
def test_complete_abstention_preserves_rows(env, ctx, options, reason):
    size = len(env) if env is not None else len(ctx)
    w, info = case_mix_weights(env, ctx, cap=1.1, **options)
    np.testing.assert_array_equal(w, np.ones(size))
    assert info["reason"] == reason and info["effective_n"] == size
    assert info["final_max"] == 1 and info["clipped_rows"] == 0
    if reason == "missing_overlap":
        assert info["missing_cells"] == 2 and not info["overlap"]
    if reason == "insufficient_cell_count":
        assert info["overlap"] and info["min_observed_cell"] == 1
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize(
    ("env", "ctx", "options"),
    [
        (None, None, {}),
        ([], [], {}),
        ([0, 1], [0], {}),
        ([0, 1], [[0], [1]], {}),
        ([0, np.inf], [2, 2], {}),
        ([object(), 1], [2, 2], {}),
        ([0, 1], [2, 2], {"cap": True}),
        ([0, 1], [2, 2], {"cap": 0.5}),
        ([0, 1], [2, 2], {"cap": np.inf}),
        ([0, 1], [2, 2], {"min_cell": 0}),
        ([0, 1], [2, 2], {"min_cell": 3.5}),
    ],
)
def test_invalid_inputs_raise(env, ctx, options):
    with pytest.raises(ValueError):
        case_mix_weights(env, ctx, **options)
