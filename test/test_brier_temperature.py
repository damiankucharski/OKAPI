import numpy as np
import pytest

from okapi.functions import scale_vector_to_sum_1
from okapi.globals import set_backend, use_postprocessing_function
from okapi.node import LogitMeanNode, MaxNode, ValueNode
from okapi.temperature import fit_brier_temperature
from okapi.tree import Tree


def unchanged(x):
    return x


@pytest.mark.parametrize("channels", [1, 3])
def test_grid_matches_explicit_softmax_and_rebound_tree(channels):
    set_backend("numpy")
    rng = np.random.default_rng(41)
    classes = 2 if channels == 1 else channels
    x = rng.dirichlet(np.ones(classes), size=(120, 2))
    tensors = {j: x[:, j, -channels:] for j in range(2)}
    root = ValueNode([], tensors[0], 0)
    root.add_child(MaxNode([ValueNode([], tensors[1], 1)]))
    tree = Tree(root)
    post = unchanged if channels == 1 else scale_vector_to_sum_1
    with use_postprocessing_function(post):
        p = tree.predict()
        if channels == 1:
            p = np.column_stack((1 - p[:, 0], p[:, 0]))
        labels = p.argmax(1)
        tree_key = tree.structural_key()
        fitted, info = fit_brier_temperature(tree, p, labels, penalized=False)
        assert tree.structural_key() == tree_key and info["beta"] == 2.
        assert fitted.unique_value_node_ids == tree.unique_value_node_ids
        assert fitted.nodes_count == tree.nodes_count + 1
        assert isinstance(fitted.root.children[-1], LogitMeanNode)
        for entry in info["grid"]:
            exp = np.clip(p, 1e-6, 1 - 1e-6) ** entry["beta"]
            pred = exp / exp.sum(1, keepdims=True)
            expected = np.square(pred - np.eye(classes)[labels]).sum(1).mean()
            assert entry["brier"] == pytest.approx(expected, abs=1e-13)
        # Fresh held-out tensors exercise both hard endpoints and the original MAX.
        query = rng.dirichlet(np.ones(classes), size=(17, 2))
        query[:2] = np.eye(classes)[:2, None]
        bound = {j: query[:, j, -channels:] for j in range(2)}
        untreated = tree.do_pred_on_another_tensors(current_tensors=bound)
        if channels == 1:
            untreated = np.column_stack((1 - untreated[:, 0], untreated[:, 0]))
        exp = np.clip(untreated, 1e-6, 1 - 1e-6) ** info["beta"]
        expected = exp / exp.sum(1, keepdims=True)
        actual = fitted.do_pred_on_another_tensors(current_tensors=bound)
        np.testing.assert_allclose(actual, expected[:, -channels:], rtol=0, atol=1e-13)


def test_identity_preserves_hard_zeros_with_one_independent_unit():
    set_backend("numpy")
    probs = np.eye(2)[np.arange(16) % 2]
    tree = Tree(ValueNode([], probs[:, 1:], 7))
    fitted, meta = fit_brier_temperature(tree, probs, probs.argmax(1), groups=np.zeros(16))
    assert fitted.structural_key() == tree.structural_key() and fitted is not tree
    assert meta["beta"] == 1 and meta["penalty_strength"] == .25 and meta["n_eff"] == 1
    assert len(meta["grid"]) == 9
    with use_postprocessing_function(unchanged):
        np.testing.assert_array_equal(fitted.predict(), probs[:, 1:])


def test_group_validation_and_exact_flat_tie():
    set_backend("numpy")
    probs = np.full((4, 2), .5)
    tree = Tree(ValueNode([], probs[:, 1:], "a"))
    y = np.array([0, 1, 0, 1])
    _, info = fit_brier_temperature(tree, probs, y, penalized=False)
    assert info["beta"] == 1. and info["n_eff"] == len(y)
    with pytest.raises(ValueError, match="scene identifier"):
        fit_brier_temperature(tree, probs, y, groups=[1])
    with pytest.raises(ValueError, match="class index"):
        fit_brier_temperature(tree, probs, [0, 1, 0, 2])
