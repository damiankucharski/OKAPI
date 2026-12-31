"""Unit tests for OKAPI 2.1: operators, DOF-aware Pareto/1-SE, structural_key, islands, elite memetics."""

from __future__ import annotations

import numpy as np
import pytest

from okapi import HeterogeneousIslandOkapi, Okapi, select_pareto_1se
from okapi.backend.backend import Backend
from okapi.functions import scale_vector_to_sum_1
from okapi.globals import evaluation_context, postprocessing_function, set_backend, set_postprocessing_function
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
from okapi.selection import row_brier_loss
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


def test_o1_cross_engine_isolation_and_persistence(tmp_path):
    """O1: Creating a multiclass engine must not alter an existing binary tree's output."""
    rng_dir_a = tmp_path / "a"
    rng_dir_a.mkdir()
    np.save(rng_dir_a / "m0.npy", np.array([[0.2], [0.6]]))
    np.save(rng_dir_a / "m1.npy", np.array([[0.4], [0.8]]))
    gt_a = tmp_path / "gt_a.npy"
    np.save(gt_a, np.array([0, 1]))

    eng_a = HeterogeneousIslandOkapi(
        rng_dir_a,
        gt_a,
        backend="numpy",
        seed=0,
        palettes=((MEAN,),),
        objective_functions=(_brier_obj,),
    )
    bin_tree = next(t for t in eng_a.islands[0].population if t.op_nodes)
    before = np.asarray(bin_tree.predict(clear_cache=True)).copy()
    np.testing.assert_allclose(before.ravel(), [0.3, 0.7], atol=1e-12)

    # Create a multiclass engine with simplex normalization
    rng_dir_b = tmp_path / "b"
    rng_dir_b.mkdir()
    y_b = np.arange(30) % 3
    for i in (1, 2):
        np.save(rng_dir_b / f"m{i}.npy", np.eye(3)[(y_b + i) % 3])
    gt_b = tmp_path / "gt_b.npy"
    np.save(gt_b, y_b)

    eng_b = HeterogeneousIslandOkapi(
        rng_dir_b,
        gt_b,
        backend="numpy",
        seed=0,
        palettes=((MEAN,),),
        objective_functions=(_brier_obj,),
        postprocessing_function=scale_vector_to_sum_1,
    )
    # Binary tree output must remain identical despite eng_b construction
    after = np.asarray(bin_tree.predict(clear_cache=True))
    np.testing.assert_allclose(after, before, atol=1e-12)
    # Reverse order: multiclass prediction stays normalized
    mc_tree = next(t for t in eng_b.islands[0].population if t.op_nodes)
    mc_pred = np.asarray(mc_tree.predict(clear_cache=True))
    np.testing.assert_allclose(mc_pred.sum(axis=1), 1.0, atol=1e-12)
    # Save/load in a nested directory that does not yet exist (O1 + O6)
    arch_path = tmp_path / "nested_artifacts" / "mc_tree.pkl"
    mc_tree.save_tree_architecture(arch_path)
    # Change global postprocessor to identity before loading
    set_postprocessing_function(lambda x: x)
    loaded, _ = Tree.load_tree(arch_path, rng_dir_b)
    np.testing.assert_allclose(loaded.predict(clear_cache=True), mc_pred, atol=1e-12)


def test_o1_custom_postprocessor_override_and_legacy_pickle(tmp_path):
    """O1: Custom postprocessors reload via override and legacy pickles still work."""
    p0 = np.array([[0.2, 0.8], [0.6, 0.4]])
    root = ValueNode(None, p0 * 2.0, "m0")
    root.add_child(MeanNode([ValueNode(None, p0 * 2.0, "m1")]))
    t = Tree.create_tree_from_root(root)
    arch = tmp_path / "legacy.pkl"
    # Simulate an older pickle lacking eval context attributes
    del t._backend_name
    del t._postprocessing_fn
    del t._postprocessing_name
    from okapi.utils import Pickle

    Pickle.save(arch, t)
    loaded = Tree.load_tree_architecture(arch, postprocessing_function=scale_vector_to_sum_1, backend="numpy")
    loaded.root.value = p0 * 2.0
    loaded.root.children[0].children[0].value = p0 * 2.0
    out = np.asarray(loaded.predict(clear_cache=True))
    np.testing.assert_allclose(out, p0, atol=1e-12)


def test_o2_zero_mass_min_and_nonfinite_rejection(tmp_path):
    """O2: Disjoint one-hot MIN yields finite uniform probabilities matching reported Brier."""
    from okapi.operators import MIN

    fit_dir = tmp_path / "disjoint"
    fit_dir.mkdir()
    y = np.arange(30) % 3
    for i in (1, 2):
        np.save(fit_dir / f"m{i}.npy", np.eye(3)[(y + i) % 3])
    gt_path = tmp_path / "gt.npy"
    np.save(gt_path, y)

    eng = HeterogeneousIslandOkapi(
        fit_dir,
        gt_path,
        backend="numpy",
        seed=0,
        palettes=((MIN,),),
        objective_functions=(_brier_obj,),
        postprocessing_function=scale_vector_to_sum_1,
    )
    eng.train(1)
    selected, info = eng.select_pareto_tree()
    preds = np.asarray(selected.predict(clear_cache=True))
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.0)
    np.testing.assert_allclose(preds.sum(axis=1), 1.0, atol=1e-12)
    recomputed = float(row_brier_loss(preds, y).mean())
    np.testing.assert_allclose(info["chosen_mean_loss"], recomputed, atol=1e-12)

    # Nonfinite outputs must be rejected by row_brier_loss and select_pareto_1se
    bad = ValueNode(None, np.array([[np.nan, 1.0, 0.0]]), "bad")
    with pytest.raises(ValueError, match="nonfinite"):
        row_brier_loss(bad.value, np.array([0]))
    with pytest.raises(ValueError, match="invalid"):
        select_pareto_1se([Tree.create_tree_from_root(bad)], np.array([0]))

    # NumPy nonfinite preservation and float64 precision
    np_mixed = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)
    np_out = scale_vector_to_sum_1(np_mixed)
    assert np_out.dtype == np.float64
    np.testing.assert_allclose(np_out[0], np.full(3, 1.0 / 3.0), atol=1e-15)
    assert not np.all(np.isfinite(np_out[1]))
    np.testing.assert_allclose(np_out[2], np.array([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0]), atol=1e-15)

    # Torch backend zero-mass, nonfinite preservation, and float64 consistency
    import torch

    with evaluation_context("torch"):
        t_zero = torch.zeros((4, 3), dtype=torch.float32)
        t_out = scale_vector_to_sum_1(t_zero)
        assert t_out.dtype == torch.float32
        assert torch.all(torch.isfinite(t_out))
        np.testing.assert_allclose(t_out.numpy(), np.full((4, 3), 1.0 / 3.0), atol=1e-6)

        t_int_zero = torch.zeros((2, 3), dtype=torch.int64)
        t_int_out = scale_vector_to_sum_1(t_int_zero)
        assert t_int_out.dtype == torch.float64
        np.testing.assert_allclose(t_int_out.numpy(), np.full((2, 3), 1.0 / 3.0), atol=1e-15)

        t_mixed = torch.tensor([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]], dtype=torch.float64)
        t_mixed_out = scale_vector_to_sum_1(t_mixed)
        assert t_mixed_out.dtype == torch.float64
        np.testing.assert_allclose(t_mixed_out[0].numpy(), np.full(3, 1.0 / 3.0), atol=1e-15)
        assert not torch.all(torch.isfinite(t_mixed_out[1]))


def test_o3_strict_label_and_loss_validation(tmp_path):
    """O3: Mismatched label lengths, out-of-range labels, and bad custom losses fail loudly."""
    d = tmp_path / "mismatched"
    d.mkdir()
    np.save(d / "m0.npy", np.full((100, 1), 0.48))
    np.save(d / "m1.npy", np.full((100, 1), 0.52))
    gt_one = tmp_path / "gt_one.npy"
    np.save(gt_one, np.array([1]))
    with pytest.raises(ValueError, match="sample count"):
        HeterogeneousIslandOkapi(d, gt_one, backend="numpy", palettes=((MEAN,),), objective_functions=(_brier_obj,))

    # Reverse mismatch: 1 row with 100 labels
    d1 = tmp_path / "one_row"
    d1.mkdir()
    np.save(d1 / "m0.npy", np.array([[0.48]]))
    np.save(d1 / "m1.npy", np.array([[0.52]]))
    gt_100 = tmp_path / "gt_100.npy"
    np.save(gt_100, np.zeros(100, dtype=int))
    with pytest.raises(ValueError, match="sample count"):
        HeterogeneousIslandOkapi(d1, gt_100, backend="numpy", palettes=((MEAN,),), objective_functions=(_brier_obj,))

    # Valid 1-row dataset works
    gt_valid_1 = tmp_path / "gt_v1.npy"
    np.save(gt_valid_1, np.array([1]))
    eng_1 = HeterogeneousIslandOkapi(d1, gt_valid_1, backend="numpy", palettes=((MEAN,),), objective_functions=(_brier_obj,))
    eng_1.train(1)
    _, diag = eng_1.select_pareto_tree()
    assert np.isfinite(diag["chosen_mean_loss"])

    # Custom row_loss_fn returning wrong length raises ValueError
    tree = eng_1.pareto_trees[0]
    with pytest.raises(ValueError, match="row_loss_fn"):
        select_pareto_1se([tree], np.array([1]), row_loss_fn=lambda p, y: np.array([0.1, 0.2]))


def test_o4_hard_evaluation_budget(tmp_path):
    """O4: max_evaluations is a hard cap across initialization, evolution, and memetics."""
    d = tmp_path / "budget"
    d.mkdir()
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, 128)
    for i in range(6):
        p = np.clip(np.where(y == 1, 0.75, 0.25) + rng.normal(0, 0.15, 128), 0.02, 0.98)[:, None]
        np.save(d / f"m{i}.npy", p)
    gt = tmp_path / "gt.npy"
    np.save(gt, y)

    for cap in (1, 120):
        eng = HeterogeneousIslandOkapi(
            d,
            gt,
            backend="numpy",
            seed=0,
            memetic_trials=4,
            objective_functions=(_brier_obj,),
        )
        eng.train(iterations=20, max_evaluations=cap)
        assert eng.total_evaluations <= cap
        assert sum(eng.evaluations_per_island) == eng.total_evaluations
        best, diag = eng.select_pareto_tree()
        assert best.nodes_count >= 1
        assert np.isfinite(diag["chosen_mean_loss"])


def test_resume_scores_pending_seeds_before_parent_selection(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    y = np.array([0, 1])
    np.save(tmp_path / "y.npy", y)
    for i, p in enumerate(([0.2, 0.6], [0.4, 0.8])):
        np.save(models / f"m{i}.npy", np.array(p)[:, None])
    engine = HeterogeneousIslandOkapi(
        models, tmp_path / "y.npy", palettes=((MEAN,),), objective_functions=(_brier_obj,), backend="numpy", postprocessing_function=None
    )
    island = engine.islands[0]
    original = list(island.population)
    # With two providers, many of the shallow mean seeds coincide.
    assert len({tree.structural_key() for tree in original}) < len(original)
    for cap in (1, 2, len(original)):
        engine.train(1, max_evaluations=cap)
        assert engine.total_evaluations == cap
        assert island.population == original[:cap]
        assert island.fitnesses is not None
        np.testing.assert_allclose(island.fitnesses[:, 0], [_brier_obj(t.predict(), y) for t in island.population])
        assert engine.pareto_trees

    # Enough for one new candidate after deduplication. Retain all scored parents.
    engine.train(1, max_evaluations=len(original) + 1)
    assert engine.total_evaluations <= len(original) + 1
    assert len(island.population) >= island.tournament_size
    np.testing.assert_allclose(island.fitnesses[:, 0], [_brier_obj(t.predict(), y) for t in island.population])
    engine.train(2, max_evaluations=100)
    assert len(original) < engine.total_evaluations <= 100
    assert np.isfinite(engine.select_pareto_tree()[1]["chosen_mean_loss"])


@pytest.mark.parametrize("p", [[-0.1, 1.0], [0.0, 1.1]])
def test_binary_brier_rejects_out_of_range_scores(p):
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="Binary probabilities"):
        row_brier_loss(np.asarray(p), y)
    tree = Tree.create_tree_from_root(ValueNode(None, np.asarray(p)[:, None], "invalid"))
    with pytest.raises(ValueError, match="Binary probabilities"):
        select_pareto_1se([tree], y)
    np.testing.assert_array_equal(row_brier_loss(np.array([-1e-14, 1.0 + 1e-14]), y), [0, 0])


def test_o5_full_precision_fitness_preserves_better_candidate(tmp_path):
    """O5: Full-precision fitness preserves the 3-node mean tree that rounding drops."""
    d = tmp_path / "precision"
    d.mkdir()
    np.save(d / "m0.npy", np.full((100, 1), 0.48))
    np.save(d / "m1.npy", np.full((100, 1), 0.52))
    gt = tmp_path / "gt.npy"
    y = np.array([0, 1] * 50)
    np.save(gt, y)

    eng_full = HeterogeneousIslandOkapi(d, gt, backend="numpy", seed=4, palettes=((MEAN,),), population_size=2, objective_functions=(_brier_obj,))
    trees = list(eng_full.islands[0].population)[:3]
    raw = np.array([[_brier_obj(t.predict(clear_cache=True), y)] for t in trees])
    front_full, _ = choose_pareto(trees, raw, 3, (maximize,), True, complexity_mode="dof")
    front_round, _ = choose_pareto(trees, raw.round(3), 3, (maximize,), True, complexity_mode="dof")
    assert sorted(t.nodes_count for t in front_full) == [1, 1, 3]
    assert sorted(t.nodes_count for t in front_round) == [1, 1]
    _, d0 = select_pareto_1se(front_full, y, se_factor=0.0)
    _, d1 = select_pareto_1se(front_full, y, se_factor=1.0)
    np.testing.assert_allclose(d0["chosen_mean_loss"], 0.5000, atol=1e-6)
    np.testing.assert_allclose(d1["chosen_mean_loss"], 0.5008, atol=1e-6)

    eng_full.train(1)
    assert any(t.nodes_count == 3 for t in eng_full.pareto_trees)

    eng_round = HeterogeneousIslandOkapi(
        d,
        gt,
        backend="numpy",
        seed=4,
        palettes=((MEAN,),),
        population_size=2,
        fitness_precision=3,
        objective_functions=(_brier_obj,),
    )
    eng_round.train(1)
    assert all(t.nodes_count == 1 for t in eng_round.pareto_trees)


def test_tree_evaluation_recalculate_and_predict_consistent_before_and_after_reload(tmp_path):
    """Round 2 #1: evaluation, recalculate, predict, and reload all agree under bound context."""
    from okapi.functions import set_multiclass_postprocessing
    from okapi.globals import _passthrough
    from okapi.node import MinNode
    from okapi.tree import Tree

    prev_pf = postprocessing_function._postprocessing_function
    try:
        set_postprocessing_function(_passthrough)
        d = tmp_path / "mc_zero"
        d.mkdir()
        a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        b = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        np.save(d / "m0.npy", a)
        np.save(d / "m1.npy", b)

        root = ValueNode(None, a, "m0.npy")
        root.add_child(MinNode([ValueNode(None, b, "m1.npy")]))
        tree = Tree.create_tree_from_root(root, backend_name="numpy", postprocessing_fn=scale_vector_to_sum_1)

        expected = np.full((2, 3), 1.0 / 3.0)
        np.testing.assert_allclose(tree.predict(), expected, atol=1e-12)
        np.testing.assert_allclose(tree.recalculate(), expected, atol=1e-12)
        np.testing.assert_allclose(tree.predict(), expected, atol=1e-12)
        np.testing.assert_allclose(tree.evaluation, expected, atol=1e-12)
        np.testing.assert_allclose(tree.predict(), expected, atol=1e-12)

        # Even if the global postprocessor switches to multiclass or passthrough, saved/reloaded matches.
        arch = tmp_path / "nested" / "min_tree.pkl"
        tree.save_tree_architecture(arch)
        set_multiclass_postprocessing()
        set_postprocessing_function(_passthrough)

        loaded, _ = Tree.load_tree(arch, d)
        np.testing.assert_allclose(loaded.evaluation, expected, atol=1e-12)
        np.testing.assert_allclose(loaded.recalculate(), expected, atol=1e-12)
        np.testing.assert_allclose(loaded.predict(), expected, atol=1e-12)
        np.testing.assert_allclose(loaded.do_pred_on_another_tensors(preds_directory=d), expected, atol=1e-12)
    finally:
        set_postprocessing_function(prev_pf)


def test_explicit_none_postprocessing_ignores_global_multiclass(tmp_path):
    """Round 2 #2: explicit postprocessing_function=None binds passthrough instead of global."""
    from okapi.functions import set_multiclass_postprocessing

    prev_pf = postprocessing_function._postprocessing_function
    try:
        d = tmp_path / "bin_iso"
        d.mkdir()
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        m0 = np.array([[0.2], [0.8], [0.3], [0.7], [0.1], [0.9], [0.25], [0.75]])
        m1 = np.array([[0.4], [0.6], [0.2], [0.8], [0.3], [0.7], [0.45], [0.55]])
        np.save(d / "m0.npy", m0)
        np.save(d / "m1.npy", m1)
        gt = tmp_path / "gt.npy"
        np.save(gt, y)

        set_multiclass_postprocessing()
        eng_single = Okapi(
            preds_source=d,
            gt_path=gt,
            population_size=2,
            population_multiplier=1,
            tournament_size=2,
            allowed_ops=(MEAN,),
            objective_functions=(_brier_obj,),
            objectives=(maximize,),
            backend="numpy",
            postprocessing_function=None,
            seed=0,
            show_progress=False,
        )
        eng_single.train(1)
        for t in eng_single.pareto_trees:
            pred = np.asarray(t.predict())
            assert not np.allclose(pred, 1.0)

        eng_islands = HeterogeneousIslandOkapi(
            preds_source=d,
            gt_path=gt,
            population_size=2,
            population_multiplier=1,
            tournament_size=2,
            palettes=((MEAN,),),
            objective_functions=(_brier_obj,),
            objectives=(maximize,),
            backend="numpy",
            postprocessing_function=None,
            seed=0,
            n_seeds_per_island=2,
        )
        eng_islands.train(1)
        best, _ = eng_islands.select_pareto_tree()
        assert not np.allclose(np.asarray(best.predict()), 1.0)
        assert postprocessing_function._postprocessing_function is scale_vector_to_sum_1
    finally:
        set_postprocessing_function(prev_pf)


def test_2d_column_vector_float_labels_rejected(tmp_path):
    """Round 2 #3: fractional labels in (N,), (N, 1), or transposed (1, N) shapes are rejected."""
    from okapi.fitness import average_precision_fitness

    d = tmp_path / "bad_labels"
    d.mkdir()
    np.save(d / "m0.npy", np.array([[0.1], [0.4], [0.7], [0.9]]))
    np.save(d / "m1.npy", np.array([[0.2], [0.5], [0.6], [0.8]]))

    for name, arr in (
        ("1d", np.array([0.0, 0.5, 1.0, 1.0])),
        ("col", np.array([[0.0], [0.5], [1.0], [1.0]])),
        ("row", np.array([[0.0, 0.5, 1.0, 1.0]])),
    ):
        gt = tmp_path / f"gt_{name}.npy"
        np.save(gt, arr)
        with pytest.raises(ValueError, match="integer class indices"):
            Okapi(
                preds_source=d,
                gt_path=gt,
                population_size=2,
                population_multiplier=1,
                tournament_size=2,
                backend="numpy",
                seed=0,
                show_progress=False,
            )
        with pytest.raises(ValueError, match="integer class indices"):
            HeterogeneousIslandOkapi(
                preds_source=d,
                gt_path=gt,
                population_size=2,
                population_multiplier=1,
                tournament_size=2,
                backend="numpy",
                seed=0,
            )

    pytest.importorskip("torch")
    from okapi.fitness import accuracy_fitness

    with pytest.raises(ValueError, match="integer class indices"):
        average_precision_fitness(
            np.array([[0.1], [0.4], [0.7], [0.9]]),
            np.array([[0.0], [0.5], [1.0], [1.0]]),
            task="binary",
        )
    with pytest.raises(ValueError, match="integer class indices"):
        accuracy_fitness(
            np.array([0.1, 0.2, 0.8, 0.9]),
            np.array([0.0, 0.5, 1.0, 1.0]),
            task="binary",
        )


def test_o1_cross_backend_isolation_and_torch_zero_mass(tmp_path):
    """O1 + O2: Creating a torch engine must not mutate global backend; torch MIN zero-mass matches Brier."""
    torch = pytest.importorskip("torch")
    from okapi.operators import MIN

    set_backend("numpy")
    prev_backend = Backend.get_backend()

    dir_np = tmp_path / "np_eng"
    dir_np.mkdir()
    np.save(dir_np / "m0.npy", np.array([[0.2], [0.6]]))
    np.save(dir_np / "m1.npy", np.array([[0.4], [0.8]]))
    gt_np = tmp_path / "gt_np.npy"
    y_np = np.array([0, 1])
    np.save(gt_np, y_np)

    eng_np = HeterogeneousIslandOkapi(
        dir_np,
        gt_np,
        backend="numpy",
        seed=0,
        palettes=((MEAN,),),
        objective_functions=(_brier_obj,),
    )
    np_tree = next(t for t in eng_np.islands[0].population if t.op_nodes)
    before = np.asarray(np_tree.predict(clear_cache=True)).copy()
    np.testing.assert_allclose(before.ravel(), [0.3, 0.7], atol=1e-12)

    dir_pt = tmp_path / "pt_eng"
    dir_pt.mkdir()
    y_pt = np.arange(30) % 3
    for i in (1, 2):
        torch.save(torch.tensor(np.eye(3)[(y_pt + i) % 3], dtype=torch.float64), dir_pt / f"m{i}.pt")
    gt_pt = tmp_path / "gt_pt.pt"
    torch.save(torch.tensor(y_pt, dtype=torch.int64), gt_pt)

    eng_pt = HeterogeneousIslandOkapi(
        dir_pt,
        gt_pt,
        backend="torch",
        seed=0,
        palettes=((MIN,),),
        objective_functions=(_brier_obj,),
        postprocessing_function=scale_vector_to_sum_1,
    )
    # Global backend must stay untouched.
    assert Backend.get_backend() is prev_backend

    # NumPy tree prediction and direct select_pareto_1se still work under unchanged backend.
    after = np.asarray(np_tree.predict(clear_cache=True))
    np.testing.assert_allclose(after, before, atol=1e-12)
    _, np_diag = select_pareto_1se([np_tree], y_np)
    assert np.isfinite(np_diag["chosen_mean_loss"])

    # End-to-end torch engine with disjoint one-hot MIN produces finite uniform probabilities.
    eng_pt.train(1)
    assert Backend.get_backend() is prev_backend
    selected, info = eng_pt.select_pareto_tree()
    preds = selected.predict(clear_cache=True).detach().cpu().numpy()
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.0)
    np.testing.assert_allclose(preds.sum(axis=1), 1.0, atol=1e-12)
    recomputed = float(row_brier_loss(preds, y_pt).mean())
    np.testing.assert_allclose(info["chosen_mean_loss"], recomputed, atol=1e-12)

    # Direct select_pareto_1se works on torch trees even when global backend is numpy.
    _, pt_diag = select_pareto_1se([selected], torch.tensor(y_pt, dtype=torch.int64))
    np.testing.assert_allclose(pt_diag["chosen_mean_loss"], recomputed, atol=1e-12)


def test_o2_select_pareto_1se_rejects_out_of_range_candidate_and_keeps_valid():
    """O2: Finite out-of-range predictions reject only that candidate, while bad gt still raises."""
    y_bin = np.array([0, 1])
    bad_bin = Tree.create_tree_from_root(ValueNode(None, np.array([[0.1], [1.2]]), "bad_bin"))
    good_bin = Tree.create_tree_from_root(ValueNode(None, np.array([[0.1], [0.9]]), "good_bin"))
    chosen, diag = select_pareto_1se([bad_bin, good_bin], y_bin)
    assert chosen is good_bin
    assert diag["rejected_count"] == 1

    y_mc = np.array([0, 1])
    bad_mc = Tree.create_tree_from_root(ValueNode(None, np.array([[-0.1, 1.1, 0.0], [0.2, 0.8, 0.0]]), "bad_mc"))
    good_mc = Tree.create_tree_from_root(ValueNode(None, np.array([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0]]), "good_mc"))
    chosen_mc, diag_mc = select_pareto_1se([bad_mc, good_mc], y_mc)
    assert chosen_mc is good_mc
    assert diag_mc["rejected_count"] == 1

    # Invalid gt must raise immediately rather than being treated as a rejected candidate.
    with pytest.raises(ValueError, match="Labels must lie in"):
        select_pareto_1se([good_bin], np.array([0, 5]))


def test_o3_1d_predictions_validate_labels(tmp_path):
    """O3: 1D prediction arrays still enforce integer and range validation on 1D labels."""
    d = tmp_path / "preds_1d"
    d.mkdir()
    np.save(d / "m0.npy", np.array([0.1, 0.4, 0.7, 0.9]))
    np.save(d / "m1.npy", np.array([0.2, 0.5, 0.6, 0.8]))

    gt_frac = tmp_path / "gt_frac.npy"
    np.save(gt_frac, np.array([0.0, 0.5, 1.0, 1.0]))
    with pytest.raises(ValueError, match="integer class indices"):
        Okapi(
            preds_source=d,
            gt_path=gt_frac,
            population_size=2,
            population_multiplier=1,
            tournament_size=2,
            backend="numpy",
            seed=0,
            show_progress=False,
        )

    gt_oob = tmp_path / "gt_oob.npy"
    np.save(gt_oob, np.array([0, 1, 2, 0]))
    with pytest.raises(ValueError, match="Labels must lie in"):
        Okapi(
            preds_source=d,
            gt_path=gt_oob,
            population_size=2,
            population_multiplier=1,
            tournament_size=2,
            backend="numpy",
            seed=0,
            show_progress=False,
        )


def test_o4_memetic_polish_with_small_population_under_tight_budget(tmp_path):
    """O4: choose_pareto_then_proximity and _polish_pareto_elite handle len(pop) < population_size."""
    from okapi.population import choose_pareto_then_proximity

    # All candidates are Pareto-optimal (complexity vs fitness trade-off), with len(trees) < n.
    t1 = Tree.create_tree_from_root(ValueNode(None, np.array([[0.2], [0.8]]), "m0"))
    r2 = ValueNode(None, np.array([[0.2], [0.8]]), "m0")
    r2.add_child(WeightedMeanNode([ValueNode(None, np.array([[0.4], [0.6]]), "m1")], weights=[0.5, 0.5]))
    t2 = Tree.create_tree_from_root(r2)
    fits = np.array([[0.8], [0.95]], dtype=np.float64)
    sel_t, sel_f = choose_pareto_then_proximity([t1, t2], fits, (maximize,), n=10, minimize_node_count=True)
    assert len(sel_t) == 2
    assert sel_f.shape == (2, 1)

    d = tmp_path / "mem_small"
    d.mkdir()
    y = np.array([0, 1, 0, 1, 0, 1])
    np.save(d / "m0.npy", np.array([[0.2], [0.8], [0.3], [0.7], [0.25], [0.75]]))
    np.save(d / "m1.npy", np.array([[0.45], [0.55], [0.4], [0.6], [0.48], [0.52]]))
    gt = tmp_path / "gt.npy"
    np.save(gt, y)

    eng = Okapi(
        preds_source=d,
        gt_path=gt,
        population_size=2,
        population_multiplier=1,
        tournament_size=2,
        allowed_ops=(WeightedMeanNode,),
        objective_functions=(_brier_obj,),
        objectives=(maximize,),
        backend="numpy",
        memetic_trials=2,
        seed=0,
        show_progress=False,
    )
    # Simulate a budget-shrunk population smaller than population_size containing a parametric elite.
    eng.population_size = 10
    eng.population = [t2.copy()]
    eng.population[0].set_eval_context("numpy", None)
    eng.population[0].root.value = np.load(d / "m0.npy")
    eng.population[0].root.children[0].children[0].value = np.load(d / "m1.npy")
    eng.fitnesses = eng._format_fitness(eng._calculate_fitnesses(eng.population))
    eng._polish_pareto_elite(max_evals=5)
    assert len(eng.population) == eng.fitnesses.shape[0]
    assert len(eng.population) <= eng.population_size


def test_tree_init_with_context_clears_stale_cache():
    """Tree.__init__ with explicit context clears stale cached evaluations on the root."""
    p = np.array([[0.2, 0.8], [0.6, 0.4]])
    root = ValueNode(None, p * 2.0, "m0")
    root.add_child(MeanNode([ValueNode(None, p * 2.0, "m1")]))
    # Pre-populate a stale unnormalized cache entry.
    root.evaluation = p * 2.0
    tree = Tree(root, backend_name="numpy", postprocessing_fn=scale_vector_to_sum_1)
    assert tree.root.evaluation is None
    np.testing.assert_allclose(tree.evaluation, p, atol=1e-12)


def test_to_numpy_supports_duck_typed_and_mixed_backends():
    """Shared to_numpy works for NumPy under PyTorch backend and duck-typed .numpy() tensors (e.g. tinygrad)."""
    from okapi.globals import to_numpy

    class _DummyLazyTensor:
        def __init__(self, data):
            self._data = data

        def numpy(self):
            return np.asarray(self._data, dtype=np.float64)

    arr = np.array([[0.2], [0.8]])
    set_backend("torch")
    assert Backend.get_backend().to_numpy(arr) is arr
    assert to_numpy(arr) is arr
    np.testing.assert_array_equal(Backend.get_backend().to_numpy([0, 1]), np.array([0, 1]))
    np.testing.assert_array_equal(to_numpy([0, 1]), np.array([0, 1]))
    _, diag = select_pareto_1se([Tree.create_tree_from_root(ValueNode(None, arr, "m0"))], [0, 1])
    assert np.isfinite(diag["chosen_mean_loss"])
    np.testing.assert_allclose(to_numpy(_DummyLazyTensor([[0.3], [0.7]])), [[0.3], [0.7]], atol=1e-12)
    set_backend("numpy")
    np.testing.assert_allclose(to_numpy(_DummyLazyTensor([[0.4], [0.6]])), [[0.4], [0.6]], atol=1e-12)
    torch = pytest.importorskip("torch")
    t = torch.tensor([[0.1], [0.9]])
    np.testing.assert_allclose(to_numpy(t), [[0.1], [0.9]], atol=1e-6)
