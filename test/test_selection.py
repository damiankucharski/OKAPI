"""Unit tests for Brier loss and paired 1-SE Pareto selection in okapi.selection."""

import numpy as np
import pytest

from okapi import select_pareto_1se
from okapi.functions import scale_vector_to_sum_1
from okapi.globals import set_backend, set_postprocessing_function
from okapi.node import ClassWeightedLogitNode, LogitMeanNode, ValueNode, WeightedLogitMeanNode
from okapi.selection import row_brier_loss
from okapi.tree import Tree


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


@pytest.mark.parametrize("p", [[-0.1, 1.0], [0.0, 1.1]])
def test_binary_brier_rejects_out_of_range_scores(p):
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="Binary probabilities"):
        row_brier_loss(np.asarray(p), y)
    tree = Tree.create_tree_from_root(ValueNode(None, np.asarray(p)[:, None], "invalid"))
    with pytest.raises(ValueError, match="Binary probabilities"):
        select_pareto_1se([tree], y)
    np.testing.assert_array_equal(row_brier_loss(np.array([-1e-14, 1.0 + 1e-14]), y), [0, 0])


def test_row_brier_and_select_pareto_1se_reject_nonfinite_outputs():
    bad = ValueNode(None, np.array([[np.nan, 1.0, 0.0]]), "bad")
    with pytest.raises(ValueError, match="nonfinite"):
        row_brier_loss(bad.value, np.array([0]))
    with pytest.raises(ValueError, match="invalid"):
        select_pareto_1se([Tree.create_tree_from_root(bad)], np.array([0]))


def test_select_pareto_1se_rejects_out_of_range_candidate_and_keeps_valid():
    """Finite out-of-range predictions reject only that candidate, while bad gt still raises."""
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


def test_select_pareto_1se_rejects_invalid_custom_row_loss_shape():
    tree = Tree.create_tree_from_root(ValueNode(None, np.array([[0.5]]), "m0"))
    with pytest.raises(ValueError, match="row_loss_fn"):
        select_pareto_1se([tree], np.array([1]), row_loss_fn=lambda p, y: np.array([0.1, 0.2]))
