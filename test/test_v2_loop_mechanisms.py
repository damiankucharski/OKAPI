"""Unit tests for research/okapi-v2-loop: nodes, 1-SE selection, structural_key, islands, memetic search."""

from __future__ import annotations

import numpy as np
import pytest

from okapi.globals import set_backend, set_postprocessing_function
from okapi.functions import scale_vector_to_sum_1
from okapi.islands import HeterogeneousIslandOkapi
from okapi.node import (
    ClassWeightedLogitNode,
    ProbXorNode,
    SpreadDampenedMeanNode,
    ValueNode,
    WeightedLogitMeanNode,
)
from okapi.okapi import Okapi
from okapi.operators import (
    CLASS_WEIGHTED_LOGIT,
    MEAN,
    PROB_XOR,
    SPREAD_DAMPENED,
    WEIGHTED_LOGIT_MEAN,
)
from okapi.pareto import maximize
from okapi.selection import select_pareto_1se
from okapi.tree import Tree


def _brier_obj(pred, gt):
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(gt).ravel().astype(int)
    if p.ndim == 1:
        p = p[:, None]
    if p.shape[1] == 1:
        return 1.0 - float(np.mean((p[:, 0] - y) ** 2))
    return 1.0 - 0.5 * float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1)))


def test_weighted_logit_bias_shifts_binary_output():
    set_backend("numpy")
    set_postprocessing_function(lambda x: x)
    x0 = np.full((8, 1), 0.5)
    x1 = np.full((8, 1), 0.5)
    root = ValueNode(None, x0, "m0")
    child = ValueNode(None, x1, "m1")
    node = WeightedLogitMeanNode([child], [1.0, 1.0], bias=2.0)
    root.add_child(node)
    tree = Tree.create_tree_from_root(root)
    pred = tree.predict(clear_cache=True)
    np.testing.assert_allclose(pred, 1.0 / (1.0 + np.exp(-2.0)), atol=1e-6)
    # Copy preserves bias
    copied = tree.copy()
    np.testing.assert_allclose(copied.predict(clear_cache=True), pred, atol=1e-6)


def test_class_weighted_logit_routes_per_class_channels():
    set_backend("numpy")
    set_postprocessing_function(scale_vector_to_sum_1)
    # Model 0 strongly predicts class 0; Model 1 strongly predicts class 1.
    p0 = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])
    p1 = np.array([[0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    root = ValueNode(None, p0, "m0")
    c1 = ValueNode(None, p1, "m1")
    # Put all weight on model 0 for class 0 and on model 1 for class 2.
    weights = np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    node = ClassWeightedLogitNode([c1], weights)
    root.add_child(node)
    tree = Tree.create_tree_from_root(root)
    out = tree.predict(clear_cache=True)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-6)
    assert out[0, 0] > 0.7  # Row 0: model 0 fires class 0
    assert out[1, 2] > 0.7  # Row 1: model 1 fires class 2
    # Test add_child / remove_child / mutate_params
    c2 = ValueNode(None, p0, "m2")
    node.add_child(c2)
    assert node._weights.shape == (3, 3)
    node.remove_child(c2)
    assert node._weights.shape == (2, 3)
    assert node.mutate_params(0.1)


def test_spread_dampened_mean_dampens_low_spread_rows():
    set_backend("numpy")
    set_postprocessing_function(lambda x: x)
    # Row 0: unanimous (zero spread) at 0.7; Row 1: spread out around same mean logit
    a = np.array([[0.70], [0.92]])
    b = np.array([[0.70], [0.35]])
    # Adjust b[1] so mean logit equals logit(0.70)
    target_l = np.log(0.7 / 0.3)
    l_a1 = np.log(0.92 / 0.08)
    l_b1 = 2 * target_l - l_a1
    b[1, 0] = 1.0 / (1.0 + np.exp(-l_b1))

    root = ValueNode(None, a, "m0")
    c1 = ValueNode(None, b, "m1")
    node = SpreadDampenedMeanNode([c1], w_low=0.5, w_high=4.0, tau=0.8, gamma=8.0)
    root.add_child(node)
    out = Tree.create_tree_from_root(root).predict(clear_cache=True)
    # High-spread row receives much sharper positive probability than unanimous low-spread row.
    assert out[1, 0] > out[0, 0] + 0.25


def test_prob_xor_exact_binary_formula():
    set_backend("numpy")
    set_postprocessing_function(lambda x: x)
    a = np.array([[0.9], [0.9], [0.1], [0.1]])
    b = np.array([[0.9], [0.1], [0.9], [0.1]])
    root = ValueNode(None, a, "m0")
    c1 = ValueNode(None, b, "m1")
    root.add_child(ProbXorNode([c1]))
    out = Tree.create_tree_from_root(root).predict(clear_cache=True)
    expected = a * (1 - b) + (1 - a) * b
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_structural_key_distinguishes_precise_parameters():
    set_backend("numpy")
    x = np.array([[0.6], [0.4]])
    r1 = ValueNode(None, x, "m0")
    r1.add_child(WeightedLogitMeanNode([ValueNode(None, x, "m1")], [1.01, 1.01], bias=0.01))
    r2 = ValueNode(None, x, "m0")
    r2.add_child(WeightedLogitMeanNode([ValueNode(None, x, "m1")], [1.04, 1.04], bias=0.04))
    t1, t2 = Tree.create_tree_from_root(r1), Tree.create_tree_from_root(r2)
    assert repr(t1) == repr(t2)
    assert t1.structural_key() != t2.structural_key()


def test_select_pareto_1se_prefers_smaller_tree_when_difference_is_noise():
    set_backend("numpy")
    set_postprocessing_function(lambda x: x)
    rng = np.random.default_rng(0)
    n = 100
    y = rng.integers(0, 2, size=n)
    p_small = np.where(y == 1, 0.72, 0.28)[:, None]
    # Better on 55 rows and worse on 45 rows -> tiny net gain (< 1 paired SE), yet strictly lower mean loss
    delta = np.where(np.arange(n) < 55, 0.04, -0.04)
    p_big = np.clip(p_small[:, 0] + (2 * y - 1) * delta, 0.05, 0.95)[:, None]
    t_small = Tree.create_tree_from_root(ValueNode(None, p_small, "m0"))
    r_big = ValueNode(None, p_big, "m0")
    r_big.add_child(WeightedLogitMeanNode([ValueNode(None, p_big, "m1")], [0.5, 0.5], bias=0.0))
    t_big = Tree.create_tree_from_root(r_big)

    chosen_1se, diag = select_pareto_1se([t_small, t_big], y, se_factor=1.0)
    assert chosen_1se is t_small
    assert diag["chosen_nodes"] == 1 and diag["best_nodes"] == 3
    chosen_0se, _ = select_pareto_1se([t_small, t_big], y, se_factor=0.0)
    assert chosen_0se is t_big


def test_heterogeneous_islands_and_memetic_trials_run_end_to_end(tmp_path):
    set_backend("numpy")
    set_postprocessing_function(lambda x: x)
    rng = np.random.default_rng(42)
    n = 120
    y = rng.integers(0, 2, size=n)
    fit_dir = tmp_path / "fit"
    fit_dir.mkdir()
    for i in range(4):
        p = np.clip(np.where(y == 1, 0.75, 0.25) + rng.normal(0, 0.15, n), 0.02, 0.98)[:, None]
        np.save(fit_dir / f"m{i}.npy", p)
    gt_path = tmp_path / "gt.npy"
    np.save(gt_path, y)

    engine = HeterogeneousIslandOkapi(
        preds_source=fit_dir,
        gt_path=gt_path,
        population_size=6,
        population_multiplier=2,
        tournament_size=2,
        objective_functions=(_brier_obj,),
        objectives=(maximize,),
        max_nodes=15,
        migration_interval=3,
        memetic_trials=2,
        n_seeds_per_island=4,
        seed=0,
    )
    engine.train(iterations=6)
    assert engine.total_evaluations > 0
    best_tree, diag = engine.select_pareto_tree(se_factor=1.0)
    assert best_tree.nodes_count <= 15
    assert diag["chosen_nodes"] == best_tree.nodes_count
    # Also test single-population Okapi with use_structural_key + memetic_trials
    single = Okapi(
        preds_source=fit_dir,
        gt_path=gt_path,
        population_size=4,
        population_multiplier=2,
        tournament_size=2,
        objective_functions=(_brier_obj,),
        objectives=(maximize,),
        allowed_ops=(MEAN, WEIGHTED_LOGIT_MEAN, CLASS_WEIGHTED_LOGIT, SPREAD_DAMPENED, PROB_XOR),
        max_nodes=15,
        use_structural_key=True,
        memetic_trials=2,
        show_progress=False,
        seed=0,
    )
    single.train(4)
    assert single.total_evaluations > 0
    tree_1se, _ = single.select_pareto_tree(se_factor=1.0)
    assert tree_1se.nodes_count <= 15
