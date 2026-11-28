import numpy as np
import pytest

from okapi.fold_gain import FoldGain, FoldGainScore, assign_group_folds


def test_shuffled_sorted_groups_are_whole_balanced_and_independent_of_row_order():
    ids = np.repeat(np.array(["s09", "s06", "s11", "s01", "s03", "s07", "s12"]), [4, 1, 2, 5, 2, 7, 2])
    seed = 341
    order = np.random.default_rng(seed).permutation(np.unique(ids))
    expected = {group: j % 4 for j, group in enumerate(order)}
    folds = assign_group_folds(ids, group_seed=seed)
    np.testing.assert_array_equal(folds, [expected[g] for g in ids])
    assert sorted(np.bincount(list(expected.values())).tolist()) == [1, 2, 2, 2]
    row_order = np.random.default_rng(5).permutation(len(ids))
    np.testing.assert_array_equal(assign_group_folds(ids[row_order], group_seed=seed), folds[row_order])
    np.testing.assert_array_equal(assign_group_folds(ids.astype(object), group_seed=seed), folds)


def test_anchor_is_snapshotted_and_receives_its_ordinary_fitness():
    groups = np.repeat(np.arange(5), 2)
    anchor = np.arange(10.0) / 8
    original = anchor.copy()
    criterion = FoldGain(anchor, groups, group_seed=75)
    anchor[:] = 2
    groups[:] = -1
    result = criterion.score(original)
    assert result.fold_gains == (0.0, 0.0, 0.0, 0.0)
    assert result.pooled_gain == result.robust_gain == 0
    assert criterion.anchor_mean == original.mean()
    assert result.fitness == 1 - original.mean() / 2
    with pytest.raises(ValueError):
        criterion.fold_ids[0] = 3


def test_gain_sign_and_row_weighting_with_unequal_fold_sizes():
    groups = np.repeat(["A", "B", "C", "D"], [1, 2, 3, 8])
    criterion = FoldGain(np.ones(len(groups)), groups, group_seed=18)
    per_group = np.array([-0.5, 0.125, 0.25, 0.5])
    gains = np.repeat(per_group, [1, 2, 3, 8])
    outcome = criterion.score(1 - gains)
    expected = [gains[criterion.fold_ids == k].mean() for k in range(4)]
    np.testing.assert_allclose(outcome.fold_gains, expected)
    assert outcome.robust_gain == 0.125
    assert outcome.pooled_gain == pytest.approx(gains.mean())
    assert outcome.pooled_gain != np.mean(outcome.fold_gains)
    assert outcome.fitness == 1 - 0.5 * (criterion.anchor_mean - 0.125)
    limited = criterion.score(1 - np.repeat([-0.5, -0.125, 0.25, 0.5], [1, 2, 3, 8]))
    assert limited.pooled_gain > 0 > limited.robust_gain
    assert limited.fitness < criterion.score(np.ones(len(groups))).fitness


def test_a_large_gain_in_one_group_cannot_mask_three_losing_folds():
    # Two groups share each fold. Compare the actual fold means using rows.
    groups = np.repeat(np.arange(8), np.arange(1, 9))
    base = np.ones(len(groups))
    criterion = FoldGain(base, groups, group_seed=45)
    gain = np.full(len(groups), -0.05)
    last_group = groups == 7
    gain[last_group] = 0.8
    result = criterion.score(base - gain)
    expected = [np.mean(gain[criterion.fold_ids == k]) for k in range(4)]
    np.testing.assert_allclose(result.fold_gains, expected)
    assert result.pooled_gain > 0
    assert result.robust_gain == pytest.approx(-0.05)
    assert result.fitness == pytest.approx(0.475)


def test_renaming_four_groups_can_permute_fold_ids_without_changing_scores():
    group = np.repeat([10, 20, 30, 40], [4, 1, 2, 3])
    renamed = np.choose(group // 10 - 1, [20, 30, 40, 10])
    anchor, candidate = np.linspace(0.3, 1.8, len(group)), np.linspace(0.2, 1, len(group))
    a, b = [FoldGain(anchor, g, group_seed=2) for g in (group, renamed)]
    x, y = a.score(candidate), b.score(candidate)
    assert not np.array_equal(a.fold_ids, b.fold_ids)
    np.testing.assert_allclose(np.sort(x.fold_gains), np.sort(y.fold_gains))
    assert (x.robust_gain, x.pooled_gain, x.fitness) == (y.robust_gain, y.pooled_gain, y.fitness)


@pytest.mark.parametrize("a,c,score", [([0.0, 0.0, 0.0, 2.0], [2.0, 2.0, 2.0, 0.0], -0.25), ([0.8, 0.8, 0.8, 0.0], [0.0, 0.0, 0.0, 0.0], 1.1)])
def test_unclipped_fitness_even_with_legal_full_brier_losses(a, c, score):
    result = FoldGain(a, ["a", "b", "c", "d"], group_seed=0).score(c)
    assert result.fitness == pytest.approx(score)


@pytest.mark.parametrize("groups", [[], [1, 1, 2, 3], [[1, 2], [3, 4]], [1, 2, 3, np.nan], [1, 2, 3, np.inf], [1, 2, 3, None]])
def test_invalid_groups(groups):
    with pytest.raises(ValueError):
        assign_group_folds(groups, group_seed=8)


@pytest.mark.parametrize("seed", [-1, 1.5, True, None])
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        assign_group_folds([4, 5, 6, 7], group_seed=seed)


@pytest.mark.parametrize("loss", [[1, 2, 3], [[1, 2], [3, 4]], [0, 2, 1, np.inf], [1.0, 2.0, np.nan, 0.0], ["A", "B", "C", "D"]])
def test_invalid_anchor_or_candidate_loss(loss):
    with pytest.raises(ValueError):
        FoldGain(loss, np.arange(4), group_seed=1)
    with pytest.raises(ValueError):
        FoldGain([0, 0, 0, 0], np.arange(4), group_seed=1).score(loss)


@pytest.mark.parametrize(
    "gains,pooled,robust,eligible",
    [
        ([-1.0, 0.125, 0.125, 0.125], -0.15625, 0.125, False),
        ([-0.25, -0.125, 0.75, 0.75], 0.28125, -0.125, False),
        ([-0.75, 0.25, 0.25, 0.25], 0.0, 0.25, False),
        ([-0.25, 0.0, 0.5, 0.75], 0.25, 0.0, False),
        ([0.0, 0.0, 0.0, 0.0], 0.0, 0.0, False),
        ([0.125, 0.25, 0.375, 0.5], 0.3125, 0.25, True),
    ],
)
def test_joint_gain_uses_both_unrounded_statistics(gains, pooled, robust, eligible):
    anchor = np.ones(4)
    criterion = FoldGain(anchor, np.arange(4), group_seed=6)
    r = criterion.score(anchor - gains)
    assert r.fold_gains == tuple(np.asarray(gains)[np.argsort(criterion.fold_ids)])
    assert (r.pooled_gain, r.robust_gain) == (pooled, robust)
    assert r.fitness == 1 - 0.5 * (1 - robust)
    assert r.joint_gain == min(robust, pooled)
    assert r.supports_replacement is eligible
    assert criterion.joint_fitness(r) == 1 - 0.5 * (1 - min(robust, pooled))
    # Previously constructed and serialized four-field scores remain usable.
    restored = FoldGainScore(r.fold_gains, pooled, robust, r.fitness)
    assert restored == r
    assert restored.supports_replacement is eligible
    assert criterion.joint_fitness(restored) == criterion.joint_fitness(r)


def test_joint_breeding_score_and_final_eligibility_have_distinct_roles():
    anchor = np.ones(4)
    criterion = FoldGain(anchor, np.arange(4), group_seed=6)
    a = criterion.score(anchor - [-0.90, 0.02, 0.61, 0.61])
    b = criterion.score(anchor - [0.06, 0.06, 0.06, 0.06])
    assert a.supports_replacement and b.supports_replacement
    assert criterion.joint_fitness(b) > criterion.joint_fitness(a)
    assert a.pooled_gain > b.pooled_gain


def test_strict_replacement_on_either_side_of_a_native_fitness_rounding_tie():
    anchor = np.full(4, 0.125)
    criterion = FoldGain(anchor, np.arange(4), group_seed=7)
    worse, equal, better = [criterion.score(candidate) for candidate in (np.nextafter(anchor, np.inf), anchor, np.nextafter(anchor, 0.0))]
    assert worse.joint_gain < equal.joint_gain == 0 < better.joint_gain
    assert [r.supports_replacement for r in (worse, equal, better)] == [False, False, True]
    assert all(criterion.joint_fitness(r) == 0.9375 for r in (worse, equal, better))
