import numpy as np
import pytest

from okapi.functions import scale_vector_to_sum_1
from okapi.globals import _passthrough, set_backend, use_postprocessing_function
from okapi.node import MaxNode, ValueNode, WeightedMeanNode
from okapi.simplex import fit_simplex_tree


@pytest.fixture(autouse=True)
def numpy_backend():
    set_backend("numpy")


def roots_from(x):
    return [ValueNode([], x[:, i, :], f"p{i}") for i in range(x.shape[1])]


def test_custom_multiclass_objective_prunes_only_zero_mass_and_rebinds():
    # All three providers emit different constant class distributions. The best
    # weight vector is exactly reachable by a step of 1/4 from the last vertex.
    n = 12
    x = np.broadcast_to(np.eye(3), (n, 3, 3))
    y = np.arange(n) % 3
    target = np.array([0.25, 0.0, 0.75])
    calls = []

    def objective(probs, labels):
        assert probs.shape == (n, 3)
        np.testing.assert_array_equal(labels, y)
        calls.append(1)
        return -((probs - target) ** 2).sum(axis=1).mean()

    roots = roots_from(x)
    tree, info = fit_simplex_tree(roots, y, objective=objective, multiclass=True, regularized=False)
    assert len(calls) == info["evaluations"] == 40
    np.testing.assert_array_equal(info["weights"], target)
    assert info["active_indices"] == [0, 2]
    assert info["raw_score"] == info["penalized_score"] == 0
    assert [r.id for r in tree.value_nodes] == ["p0", "p2"]
    assert len(tree.op_nodes) == 1 and isinstance(tree.op_nodes[0], WeightedMeanNode)
    assert all(not r.children for r in roots)
    query = np.random.default_rng(91).dirichlet([1, 1, 1], size=(9, 3))
    bound = {"p0": query[:, 0], "p2": query[:, 2]}
    with use_postprocessing_function(scale_vector_to_sum_1):
        np.testing.assert_allclose(tree.copy().do_pred_on_another_tensors(current_tensors=bound), 0.25 * query[:, 0] + 0.75 * query[:, 2], atol=1e-14)


def test_binary_penalty_and_identical_budget_against_exact_quadratic():
    n = 32
    y = np.arange(n) % 2
    x = np.stack((y, np.full(n, 0.5)), axis=1).astype(float)[:, :, None]
    roots = roots_from(x)
    target = np.eye(2)[y]

    def objective(prob, labels):
        assert prob.shape == target.shape
        return -np.square(prob - target).sum(axis=1).mean()

    pure, ordinary = fit_simplex_tree(roots, y, objective=objective, regularized=False)
    shrunk, regular = fit_simplex_tree(roots, y, objective=objective)
    assert ordinary["evaluations"] == regular["evaluations"] == 27
    assert pure.root.id == "p0" and not pure.root.children
    assert ordinary["lambda"] == 0 and regular["lambda"] == pytest.approx(np.sqrt(2 / n))
    weight = np.asarray(regular["weights"])
    assert np.all(weight > 0) and weight.sum() == pytest.approx(1)
    # Minimize .5*(1-w)^2 + 2*lambda*(w-.5)^2 over the two-input simplex.
    optimal = (1 + 2 * regular["lambda"]) / (1 + 4 * regular["lambda"])
    assert weight[0] == pytest.approx(optimal, abs=0.012)
    with use_postprocessing_function(_passthrough):
        p = shrunk.predict()[:, 0]
    np.testing.assert_allclose(p, x[:, :, 0] @ weight)
    assert regular["raw_score"] == pytest.approx(objective(np.column_stack((1 - p, p)), y))
    assert regular["penalty"] == pytest.approx(regular["lambda"] * ((weight - 0.5) ** 2).sum())
    assert regular["penalized_score"] == pytest.approx(regular["raw_score"] - regular["penalty"])


def test_one_compound_operand_and_equal_score_keep_start():
    a, b = roots_from(np.array([[[0.2], [0.5]], [[0.9], [0.1]]]))
    a.add_child(MaxNode([b]))
    tree, info = fit_simplex_tree([a], [1, 0], objective=lambda p, y: p[:, 1].sum())
    assert info["evaluations"] == 1 and info["weights"] == [1.0]
    with use_postprocessing_function(_passthrough):
        np.testing.assert_allclose(tree.predict()[:, 0], [0.5, 0.9])
    assert tree.root is not a
    raw = roots_from(np.array([[[0.1], [0.4], [0.9]]]))
    tree, info = fit_simplex_tree(raw, [1], objective=lambda p, y: 7.0, regularized=False)
    np.testing.assert_array_equal(info["weights"], np.full(3, 1 / 3))
    assert info["raw_score"] == 7


def test_invalid_inputs_and_nonfinite_score():
    root = ValueNode([], np.array([[1.1]]), "bad")
    with pytest.raises(ValueError, match="probability"):
        fit_simplex_tree([root], [0], objective=lambda p, y: 1.0)
    root.value = np.array([[0.5]])
    with pytest.raises(ValueError, match="class axis"):
        fit_simplex_tree([root], [2], objective=lambda p, y: 1.0)
    for bad in (np.nan, np.inf, np.array([1.0])):
        with pytest.raises(ValueError, match="finite scalar"):
            fit_simplex_tree([root], [0], objective=lambda p, y, bad=bad: bad)
