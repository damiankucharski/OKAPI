"""Unit and integration tests for HeterogeneousIslandOkapi in okapi.islands."""

import numpy as np
import pytest

from okapi import HeterogeneousIslandOkapi, Okapi, select_pareto_1se
from okapi.backend.backend import Backend
from okapi.functions import scale_vector_to_sum_1
from okapi.globals import set_backend, set_postprocessing_function
from okapi.operators import (
    CLASS_WEIGHTED_LOGIT,
    MEAN,
    MIN,
    PROB_XOR,
    SPREAD_DAMPENED,
    WEIGHTED_LOGIT_MEAN,
)
from okapi.pareto import maximize
from okapi.population import choose_pareto
from okapi.selection import row_brier_loss
from okapi.tree import Tree


def _brier_obj(pred, gt):
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(gt).ravel().astype(int)
    if p.ndim == 1:
        p = p[:, None]
    if p.shape[1] == 1:
        return 1.0 - float(np.mean((p[:, 0] - y) ** 2))
    return 1.0 - 0.5 * float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1)))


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


def test_cross_engine_isolation_and_persistence(tmp_path):
    """Creating a multiclass engine must not alter an existing binary tree's output."""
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
    # Save/load in a nested directory that does not yet exist
    arch_path = tmp_path / "nested_artifacts" / "mc_tree.pkl"
    mc_tree.save_tree_architecture(arch_path)
    # Change global postprocessor to identity before loading
    set_postprocessing_function(lambda x: x)
    loaded, _ = Tree.load_tree(arch_path, rng_dir_b)
    np.testing.assert_allclose(loaded.predict(clear_cache=True), mc_pred, atol=1e-12)


def test_cross_backend_isolation_and_torch_zero_mass(tmp_path):
    """Creating a torch engine must not mutate global backend; torch MIN zero-mass matches Brier."""
    torch = pytest.importorskip("torch")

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


def test_zero_mass_min_produces_finite_uniform_probabilities(tmp_path):
    """Disjoint one-hot MIN yields finite uniform probabilities matching reported Brier."""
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


def test_strict_label_sample_count_validation(tmp_path):
    """Mismatched label lengths fail loudly while valid one-row datasets succeed."""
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


def test_hard_evaluation_budget(tmp_path):
    """max_evaluations is a hard cap across initialization, evolution, and memetics."""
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


def test_full_precision_fitness_preserves_better_candidate(tmp_path):
    """Full-precision fitness preserves the 3-node mean tree that rounding drops."""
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
