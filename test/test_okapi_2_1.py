"""Unit tests for OKAPI 2.1: operators, DOF-aware Pareto/1-SE, structural_key, islands, elite memetics."""

from __future__ import annotations

import numpy as np
import pytest

from okapi import HeterogeneousIslandOkapi, Okapi, select_pareto_1se
from okapi.backend.backend import Backend
from okapi.functions import scale_vector_to_sum_1
from okapi.globals import postprocessing_function, set_backend, set_postprocessing_function
from okapi.node import (
    ClassWeightedLogitNode,
    CloseThresholdNode,
    LogitMeanNode,
    MeanNode,
    ProbXorNode,
    SpreadDampenedMeanNode,
    ValueNode,
    WeightedLogitMeanNode,
    WeightedMeanNode,
)
from okapi.operators import (
    CLASS_WEIGHTED_LOGIT,
    MEAN,
    PROB_XOR,
    SPREAD_DAMPENED,
    WEIGHTED_LOGIT_MEAN,
)
from okapi.pareto import maximize
from okapi.population import choose_pareto
from okapi.tree import Tree


@pytest.fixture(autouse=True)
def _restore_global_okapi_state():
    """Keep process-global backend and postprocessing isolated to each test."""
    prev_backend = Backend.get_backend()
    prev_pf = postprocessing_function._postprocessing_function
    try:
        yield
    finally:
        Backend._current_backend = prev_backend
        set_postprocessing_function(prev_pf)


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


def test_operator_param_count_and_dof_pareto_preserve_simpler_head():
    set_backend("numpy")
    set_postprocessing_function(scale_vector_to_sum_1)
    rng = np.random.default_rng(7)
    n, k, c = 60, 4, 5
    preds = [rng.dirichlet(np.ones(c), size=n) for _ in range(k)]

    def _make(op):
        r = ValueNode(None, preds[0], "m0")
        r.add_child(op)
        return Tree.create_tree_from_root(r)

    def _kids():
        return [ValueNode(None, preds[i], f"m{i}") for i in range(1, k)]

    t_mean = _make(MeanNode(_kids()))
    t_th = _make(CloseThresholdNode(_kids(), 0.5))
    t_lmn = _make(LogitMeanNode(_kids(), 1.0, 0.0))
    t_sdm = _make(SpreadDampenedMeanNode(_kids()))
    t_wmn = _make(WeightedMeanNode(_kids(), [0.25] * k))
    t_wlmn = _make(WeightedLogitMeanNode(_kids(), [1.0] * k, bias=0.0))
    t_cwlm = _make(ClassWeightedLogitNode(_kids(), np.ones((k, c))))

    assert t_mean.param_count == 0 and t_mean.total_complexity == k + 1
    assert t_th.param_count == 1
    assert t_lmn.param_count == 2
    assert t_sdm.param_count == 4
    assert t_wmn.param_count == k - 1
    assert t_wlmn.param_count == k + 1
    assert t_cwlm.param_count == k * c
    # All share identical structural nodes_count (k + 1)
    assert t_wlmn.nodes_count == t_cwlm.nodes_count == k + 1

    # Under nodes-only Pareto, a slightly higher-fitness 20-param head drops the 5-param head.
    fits = np.array([[0.80], [0.81]])
    p_nodes, _ = choose_pareto([t_wlmn, t_cwlm], fits, 2, (maximize,), True, complexity_mode="nodes")
    assert len(p_nodes) == 1 and p_nodes[0] is t_cwlm

    # Under DOF-aware Pareto, both heads coexist on the Pareto front.
    p_dof, _ = choose_pareto([t_wlmn, t_cwlm], fits, 2, (maximize,), True, complexity_mode="dof")
    assert len(p_dof) == 2 and t_wlmn in p_dof and t_cwlm in p_dof


def test_select_pareto_1se_dof_breaks_same_node_ties_by_param_count():
    set_backend("numpy")
    set_postprocessing_function(scale_vector_to_sum_1)
    rng = np.random.default_rng(11)
    n, c = 120, 4
    y = rng.integers(0, c, size=n)
    # Construct two same-node-count trees: LogitMean (2 params) vs ClassWeightedLogit (16 params)
    # where the heavy head only improves by noise (< 1 SE).
    base = np.full((n, c), 0.12)
    base[np.arange(n), y] = 0.64
    base_heavy = base.copy()
    # Slightly better on 65 rows, slightly worse on 55 rows -> tiny mean gain, well within 1 SE.
    for i in range(n):
        delta = 0.03 if i < 65 else -0.03
        base_heavy[i, y[i]] = np.clip(base_heavy[i, y[i]] + delta, 0.05, 0.90)
        rem = 1.0 - base_heavy[i, y[i]]
        for cls in range(c):
            if cls != y[i]:
                base_heavy[i, cls] = rem / (c - 1)

    r_simple = ValueNode(None, base, "m0")
    r_simple.add_child(LogitMeanNode([ValueNode(None, base, f"m{i}") for i in range(1, 4)], 1.0, 0.0))
    t_simple = Tree.create_tree_from_root(r_simple)

    r_heavy = ValueNode(None, base_heavy, "m0")
    r_heavy.add_child(ClassWeightedLogitNode([ValueNode(None, base_heavy, f"m{i}") for i in range(1, 4)], np.full((4, c), 0.25)))
    t_heavy = Tree.create_tree_from_root(r_heavy)

    assert t_simple.nodes_count == t_heavy.nodes_count
    assert t_simple.param_count < t_heavy.param_count

    chosen, diag = select_pareto_1se([t_heavy, t_simple], y, se_factor=1.0, complexity_mode="dof")
    assert chosen is t_simple
    assert diag["chosen_params"] == 2
    assert diag["best_params"] == 16
    assert diag["complexity_mode"] == "dof"


def test_elite_memetic_and_dof_islands_run_end_to_end(tmp_path):
    set_backend("numpy")
    set_postprocessing_function(scale_vector_to_sum_1)
    rng = np.random.default_rng(19)
    n, c = 120, 4
    y = rng.integers(0, c, size=n)
    fit_dir = tmp_path / "fit_mc"
    fit_dir.mkdir()
    for i in range(4):
        p = np.full((n, c), 0.15)
        p[np.arange(n), y] = 0.55
        p = np.clip(p + rng.normal(0.0, 0.06, size=(n, c)), 0.02, 0.98)
        p /= p.sum(axis=1, keepdims=True)
        np.save(fit_dir / f"m{i}.npy", p)
    gt_path = tmp_path / "gt_mc.npy"
    np.save(gt_path, y)

    engine = HeterogeneousIslandOkapi(
        preds_source=fit_dir,
        gt_path=gt_path,
        population_size=6,
        population_multiplier=2,
        tournament_size=2,
        objective_functions=(_brier_obj,),
        objectives=(maximize,),
        postprocessing_function=scale_vector_to_sum_1,
        max_nodes=15,
        migration_interval=3,
        memetic_trials=4,
        complexity_mode="dof",
        n_seeds_per_island=4,
        seed=0,
    )
    engine.train(iterations=6, max_evaluations=600)
    assert engine.total_evaluations > 0
    best_tree, diag = engine.select_pareto_tree(se_factor=1.0)
    assert best_tree.nodes_count <= 15
    assert diag["complexity_mode"] == "dof"
    assert diag["chosen_complexity"] == best_tree.total_complexity


def test_islands_default_objective_tight_budget_and_sharded_dirs(tmp_path):
    set_backend("numpy")
    set_postprocessing_function(lambda x: x)
    rng = np.random.default_rng(123)
    # 5 shard directories containing only 3 distinct models -> must cap init_pop at 3, not 5.
    shard_dirs = []
    gt_paths = []
    for shard in range(5):
        sdir = tmp_path / f"shard_{shard}"
        sdir.mkdir()
        y = rng.integers(0, 2, size=20)
        for m in range(3):
            p = np.clip(np.where(y == 1, 0.72, 0.28) + rng.normal(0, 0.12, 20), 0.02, 0.98)[:, None]
            np.save(sdir / f"m{m}.npy", p)
        gpath = tmp_path / f"gt_{shard}.npy"
        np.save(gpath, y)
        shard_dirs.append(sdir)
        gt_paths.append(gpath)

    # Default objective_functions must work out of the box, and tight max_evaluations
    # stopping after island 0 must still produce a usable merged Pareto front.
    engine = HeterogeneousIslandOkapi(
        preds_source=shard_dirs,
        gt_path=gt_paths,
        population_size=10,
        tournament_size=2,
        migration_count=2,
        minimize_complexity=True,
        n_seeds_per_island=2,
        seed=0,
    )
    assert len(engine.islands[0].ids) == 3
    engine.train(iterations=5, max_evaluations=1)
    assert len(engine.pareto_trees) >= 1
    tree, _ = engine.select_pareto_tree(se_factor=1.0)
    assert tree.nodes_count >= 1


def test_streaming_calculate_matches_op_for_new_operators():
    set_backend("numpy")
    set_postprocessing_function(lambda x: x)
    rng = np.random.default_rng(31)
    xs = [rng.uniform(0.05, 0.95, size=(16, 1)) for _ in range(4)]
    stacked = np.stack(xs, axis=0)

    def _eval_both(op_cls, *args):
        root = ValueNode(None, xs[0], "m0")
        children = [ValueNode(None, xs[i], f"m{i}") for i in range(1, len(xs))]
        op_node = op_cls(children, *args)
        root.add_child(op_node)
        streamed = Tree.create_tree_from_root(root).predict(clear_cache=True)
        batched = op_node.op(stacked)
        np.testing.assert_allclose(streamed, batched, atol=1e-12)

    _eval_both(ClassWeightedLogitNode, np.array([[1.2], [0.5], [2.1], [0.3]]), 0.4)
    _eval_both(SpreadDampenedMeanNode, 0.8, 4.5, 0.7, 3.0)
    _eval_both(ProbXorNode)
