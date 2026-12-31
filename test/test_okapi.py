"""Unit tests for the core Okapi evolutionary engine."""

import numpy as np
import pytest

from okapi import HeterogeneousIslandOkapi, Okapi
from okapi.functions import scale_vector_to_sum_1, set_multiclass_postprocessing
from okapi.globals import postprocessing_function
from okapi.node import ValueNode, WeightedMeanNode
from okapi.operators import MEAN
from okapi.pareto import maximize
from okapi.tree import Tree


def _brier_obj(pred, gt):
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(gt).ravel().astype(int)
    if p.ndim == 1:
        p = p[:, None]
    if p.shape[1] == 1:
        return 1.0 - float(np.mean((p[:, 0] - y) ** 2))
    return 1.0 - 0.5 * float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1)))


def test_explicit_none_postprocessing_ignores_global_multiclass(tmp_path):
    """Explicit postprocessing_function=None binds passthrough instead of global."""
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


def test_2d_column_vector_float_labels_rejected(tmp_path):
    """Fractional labels in (N,), (N, 1), or transposed (1, N) shapes are rejected."""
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


def test_1d_predictions_validate_labels(tmp_path):
    """1D prediction arrays still enforce integer and range validation on 1D labels."""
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


def test_memetic_polish_with_small_population_under_tight_budget(tmp_path):
    """_polish_pareto_elite handles len(population) < population_size without crashing."""
    r2 = ValueNode(None, np.array([[0.2], [0.8]]), "m0")
    r2.add_child(WeightedMeanNode([ValueNode(None, np.array([[0.4], [0.6]]), "m1")], weights=[0.5, 0.5]))
    t2 = Tree.create_tree_from_root(r2)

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
