import hashlib

import numpy as np
import pytest

import okapi.globals as state
from okapi.functions import scale_vector_to_sum_1
from okapi.ranked_prefix import fit_brier_ranked_prefix


def test_stable_individual_and_prefix_ties_and_one_provider():
    p = np.array([[0.125], [0.875]])
    state.set_backend("numpy")
    for ids in (("z",), ("z", 3, "a")):
        tree, info = fit_brier_ranked_prefix(dict.fromkeys(ids, p), [0, 1])
        assert info["ranked_ids"] == ids
        assert info["selected_ids"] == ("z",) and tree.nodes_count == 1
        assert info["evaluations"] == 2 * len(ids)
        np.testing.assert_array_equal(info["prefix_brier"], [2 * 0.125**2] * len(ids))
        with state.use_postprocessing_function(lambda x: x):
            np.testing.assert_array_equal(tree.do_pred_on_another_tensors(current_tensors={"z": 1 - p}), 1 - p)


def test_intermediate_prefix_and_missing_multiclass_label():
    # Two experts err on opposing rows; a third is confidently wrong on both.
    p = {"B": [[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]], "A": [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]], "bad": [[0.0, 0.0, 1.0]] * 2}
    state.set_backend("numpy")
    tree, info = fit_brier_ranked_prefix(p, np.array([[0], [1]]))
    assert info["ranked_ids"] == ("B", "A", "bad")
    assert info["selected_ids"] == ("B", "A")
    assert set(tree.unique_value_node_ids) == {"B", "A"}
    query = {"A": np.array([[0.25, 0.25, 0.5]]), "B": np.array([[1.0, 0.0, 0.0]])}
    with state.use_postprocessing_function(scale_vector_to_sum_1):
        np.testing.assert_allclose(tree.do_pred_on_another_tensors(current_tensors=query), [[0.625, 0.125, 0.25]])


@pytest.mark.parametrize(
    ("providers", "y"),
    [
        ({}, []),
        ([], []),
        ({True: [0.5]}, [1]),
        ({"a": [[0.2], [0.3]], "b": [[0.5]]}, [0, 1]),
        ({"a": [[np.nan]]}, [0]),
        ({"a": [[1.1]]}, [1]),
        ({"a": [[0.2, 0.6]]}, [0]),
        ({"a": [[0.1]]}, [0, 1]),
        ({"a": [[0.1]]}, [-1]),
        ({"a": [[0.1]]}, [2]),
        ({"a": [[0.1]]}, [0.5]),
        ({"a": [[0.1]]}, [np.nan]),
    ],
)
def test_reject_invalid_bindings(providers, y):
    with pytest.raises(ValueError):
        fit_brier_ranked_prefix(providers, y)


def test_binary_native_fit_does_not_use_gradients():
    torch = pytest.importorskip("torch")
    p = torch.tensor([0.125, 0.875], requires_grad=True)
    state.set_backend("pytorch")
    try:
        tree, info = fit_brier_ranked_prefix({"one": p, "two": 1 - p}, torch.tensor([0, 1]))
        assert info["selected_ids"] == ("one",) and p.grad is None
        with state.use_postprocessing_function(lambda x: x):
            result = tree.predict()
        assert not result.requires_grad
        np.testing.assert_array_equal(result.numpy(), [[0.125], [0.875]])
    finally:
        state.set_backend("numpy")


def _digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@pytest.mark.parametrize(
    ("family", "source_sha", "label_sha", "selected_count"),
    [
        # Frozen source hashes and subset sizes from FusionBench native-choice-ten/results/r01.csv.
        (
            "committee",
            "8023b1b31c9bc293816f6b4fe8dc5f5ccff45ad4a84f6ea92e729b80f852c078",
            "9fb4118ca374d10938875bf644e697f60caf8cf7cb87690f30073d09207765d3",
            10,
        ),
        (
            "needle",
            "cd15be4c11c2be6b76ff9d9b64345aef60ef7d4e77cbbc36455073e287e7ccd3",
            "9fb4118ca374d10938875bf644e697f60caf8cf7cb87690f30073d09207765d3",
            3,
        ),
        (
            "similar_classes_38",
            "8d8b3333591ae81fd6587140d225b377b947425c616b41c764dd3f1614a8cd90",
            "68e1c0b471e5b63d4a6b88c32989c117d2774e1eb2c5981a1863deac79fe532a",
            2,
        ),
        (
            "rare_shortcut_noise",
            "88f4dc980a7d9cc96ede23e41a699edc7489c3bd2b05cacdd2bd6156c8b6be68",
            "9fb4118ca374d10938875bf644e697f60caf8cf7cb87690f30073d09207765d3",
            1,
        ),
    ],
)
def test_fusionbench_archived_draws(family, source_sha, label_sha, selected_count):
    fb = pytest.importorskip("fusionbench")
    from fusionbench.eval.metrics import normalize_proba
    from fusionbench.methods.averaging import TopN

    bank = fb.generate_dataset(family, n_per_split=512, seed=721400)
    x, y = bank.fit_preds, bank.fit_y
    assert (_digest(x), _digest(y)) == (source_sha, label_sha)
    state.set_backend("numpy")
    classes = x.shape[2]
    reference = TopN("brier").fit(x, y, task="binary" if classes == 2 else "multiclass", n_classes=classes)
    ids = tuple(bank.model_ids)
    providers = {key: x[:, i] for i, key in enumerate(ids)}
    tree, info = fit_brier_ranked_prefix(providers, y)
    assert info["ranked_ids"] == tuple(ids[i] for i in reference.ranking_)
    assert info["selected_ids"] == tuple(ids[i] for i in reference.selected_indices_)
    assert len(info["selected_ids"]) == selected_count
    np.testing.assert_array_equal(info["prefix_brier"], reference.prefix_scores_)
    np.testing.assert_array_equal(list(info["individual_brier"].values()), reference.individual_scores_)
    query = {key: bank.test_preds[:, i] for i, key in enumerate(ids) if key in info["selected_ids"]}
    with state.use_postprocessing_function(scale_vector_to_sum_1):
        native = tree.do_pred_on_another_tensors(current_tensors=query)
    np.testing.assert_allclose(normalize_proba(native), reference.predict(bank.test_preds), rtol=0, atol=2e-15)
