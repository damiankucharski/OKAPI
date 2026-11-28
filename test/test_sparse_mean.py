import numpy as np
import pytest

from okapi import globals as state
from okapi.functions import scale_vector_to_sum_1
from okapi.sparse_mean import sparse_mean_size, sparse_mean_tree


@pytest.mark.parametrize("m,k", [(1, 1), (2, 2), (4, 2), (5, 3), (8, 3), (100, 10)])
def test_default_size(m, k):
    assert sparse_mean_size(m) == k


@pytest.mark.parametrize("k", [0, 4, 1.5, True, np.bool_(False)])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="k must"):
        sparse_mean_tree({j: np.array([[.1]]) for j in range(3)}, k=k)


@pytest.mark.parametrize("channels", [1, 3])
def test_every_choice_minimizes_mean_distance_and_tree_replays(channels):
    rng = np.random.default_rng(1288)
    data = rng.dirichlet(np.ones(max(channels, 2)), size=(6, 20))[:, :, :channels]
    keys = ["K", "B", "Q", "C", "M", "A"]
    bank = dict(zip(keys, data, strict=True))
    full_mean = data.mean(0)
    tree, order = sparse_mean_tree(bank, k=4)
    selected = []
    for chosen in order:
        candidates = [key for key in keys if key not in selected]
        errors = [
            np.square(np.mean([bank[key] for key in [*selected, c]], axis=0) - full_mean).sum()
            for c in candidates
        ]
        assert chosen == candidates[np.argmin(errors)]
        selected.append(chosen)
    assert set(tree.unique_value_node_ids) == set(selected)
    # Only the selected tensors are bound on fresh observations.
    query = rng.dirichlet(np.ones(max(channels, 2)), size=(4, 13))[:, :, :channels]
    query_map = dict(zip(selected, query, strict=True))
    state.set_backend("numpy")
    with state.use_postprocessing_function(scale_vector_to_sum_1 if channels > 1 else lambda x: x):
        np.testing.assert_allclose(tree.do_pred_on_another_tensors(current_tensors=query_map), query.mean(0))


def test_singleton_and_all_tied_mapping_order():
    col = np.full((5, 1), .25)
    tree, ids = sparse_mean_tree({"one": col})
    assert ids == ("one",) and tree.nodes_count == 1
    tensors = {k: col.copy() for k in ["z", "f", "a"]}
    _, ids = sparse_mean_tree(tensors, k=2)
    assert ids == ("z", "f")
    tree, ids = sparse_mean_tree(tensors, k=3)
    assert len(ids) == 3 and set(tree.unique_value_node_ids) == set(tensors)


def test_empty_or_inconsistent_data():
    with pytest.raises(ValueError, match="positive integer"):
        sparse_mean_tree({})
    with pytest.raises(ValueError):
        sparse_mean_tree({"A": np.ones((4, 1)), "B": np.ones((3, 1))})
    with pytest.raises(ValueError):
        sparse_mean_tree({"A": np.array([[1.5]])})
