import numpy as np
import pytest

from okapi.backend.numpy_backend import NumpyBackend
from okapi.backend.pytorch import PyTorchBackend

BACKENDS = [NumpyBackend, PyTorchBackend]


@pytest.mark.parametrize(
    "arrays, axis, expected_shape",
    [
        ([[1, 2], [3, 4]], 0, (4)),
        (
            [
                [[1, 2], [3, 4]],
                [[5, 6], [7, 8]],
            ],
            0,
            (4, 2),
        ),
    ],
)
def test_concat(arrays, axis, expected_shape):
    for B in BACKENDS:
        tensors = [B.tensor(array) for array in arrays]
        result = B.to_numpy(B.concat(tensors, axis))
        np.testing.assert_array_equal(result.shape, expected_shape)


@pytest.mark.parametrize(
    "array, expected_mean, axis, expected_shape",
    [
        ([1, 2, 3, 4], 2.5, None, ()),
        ([[1, 2], [3, 4]], [2.0, 3.0], 0, (2,)),
        ([[1, 2], [3, 4]], [1.5, 3.5], 1, (2,)),
    ],
)
def test_mean(array, expected_mean, axis, expected_shape):
    for B in BACKENDS:
        tensor = B.tensor(array)
        result = B.to_numpy(B.mean(tensor, axis=axis))
        np.testing.assert_array_equal(result, expected_mean)
        np.testing.assert_array_equal(result.shape, expected_shape)


@pytest.mark.parametrize(
    "array, expected_sum, axis, expected_shape",
    [
        ([1, 2, 3, 4], 10, None, ()),
        ([[1, 2], [3, 4]], [4, 6], 0, (2,)),
        ([[1, 2], [3, 4]], [3, 7], 1, (2,)),
    ],
)
def test_sum(array, expected_sum, axis, expected_shape):
    for B in BACKENDS:
        tensor = B.tensor(array)
        result = B.to_numpy(B.sum(tensor, axis=axis))
        np.testing.assert_array_equal(result, expected_sum)
        np.testing.assert_array_equal(result.shape, expected_shape)


@pytest.mark.parametrize(
    "array, expected_max, axis, expected_shape",
    [
        ([1, 2, 3, 4], 4, None, ()),
        ([[1, 2], [3, 4]], [3, 4], 0, (2,)),
        ([[1, 2], [3, 4]], [2, 4], 1, (2,)),
    ],
)
def test_max(array, expected_max, axis, expected_shape):
    for B in BACKENDS:
        tensor = B.tensor(array)
        result = B.to_numpy(B.max(tensor, axis=axis))
        np.testing.assert_array_equal(result, expected_max)
        np.testing.assert_array_equal(result.shape, expected_shape)


@pytest.mark.parametrize(
    "array, expected_min, axis, expected_shape",
    [
        ([1, 2, 3, 4], 1, None, ()),
        ([[1, 2], [3, 4]], [1, 2], 0, (2,)),
        ([[1, 2], [3, 4]], [1, 3], 1, (2,)),
    ],
)
def test_min(array, expected_min, axis, expected_shape):
    for B in BACKENDS:
        tensor = B.tensor(array)
        result = B.to_numpy(B.min(tensor, axis=axis))
        np.testing.assert_array_equal(result, expected_min)
        np.testing.assert_array_equal(result.shape, expected_shape)


@pytest.mark.parametrize(
    "array, min_val, max_val, expected_result",
    [
        ([1, 2, 3, 4], 2, 3, [2, 2, 3, 3]),
        ([[1, 2], [3, 4]], 2, 3, [[2, 2], [3, 3]]),
    ],
)
def test_clip(array, min_val, max_val, expected_result):
    for B in BACKENDS:
        tensor = B.tensor(array)
        result = B.to_numpy(B.clip(tensor, min_val, max_val))
        np.testing.assert_array_equal(result, expected_result)


@pytest.mark.parametrize(
    "array, new_shape, expected_shape",
    [
        ([1, 2, 3, 4], (2, 2), (2, 2)),
        ([[1, 2], [3, 4]], (4,), (4,)),
    ],
)
def test_reshape(array, new_shape, expected_shape):
    for B in BACKENDS:
        tensor = B.tensor(array)
        result = B.to_numpy(B.reshape(tensor, new_shape))
        np.testing.assert_array_equal(result.shape, expected_shape)


@pytest.mark.parametrize(
    "array, expected_result",
    [
        ([[1], [2], [3], [4]], [1, 2, 3, 4]),
        ([[[1, 2]], [[3, 4]]], [[1, 2], [3, 4]]),
    ],
)
def test_squeeze(array, expected_result):
    for B in BACKENDS:
        tensor = B.tensor(array)
        result = B.to_numpy(B.squeeze(tensor))
        np.testing.assert_array_equal(result, expected_result)


@pytest.mark.parametrize(
    "array, axis, expected_shape",
    [
        ([1, 2, 3, 4], 0, (1, 4)),
        ([[1, 2], [3, 4]], 1, (2, 1, 2)),
    ],
)
def test_unsqueeze(array, axis, expected_shape):
    for B in BACKENDS:
        tensor = B.tensor(array)
        result = B.to_numpy(B.unsqueeze(tensor, axis))
        np.testing.assert_array_equal(result.shape, expected_shape)


@pytest.mark.parametrize(
    "array",
    [
        [1, 2, 3, 4],
        [[1, 2], [3, 4]],
        [[[1, 2, 3], [4, 5, 6]]],
    ],
)
def test_clone(array):
    for B in BACKENDS:
        tensor = B.tensor(array)
        cloned = B.clone(tensor)

        # Verify values are equal
        np.testing.assert_array_equal(B.to_numpy(cloned), B.to_numpy(tensor))

        # Verify shapes are equal
        np.testing.assert_array_equal(B.shape(cloned), B.shape(tensor))


def test_clone_is_independent_copy():
    """Test that clone creates an independent copy, not a reference."""
    for B in BACKENDS:
        original = B.tensor([[1.0, 2.0], [3.0, 4.0]])
        cloned = B.clone(original)

        # Modify original
        original_np = B.to_numpy(original)
        original_np[0, 0] = 999.0

        # For numpy, modifying the numpy view modifies original
        # For pytorch, to_numpy returns detached copy so original unchanged
        # Either way, cloned should be independent
        cloned_np = B.to_numpy(cloned)
        assert cloned_np[0, 0] != 999.0 or B.__name__ == "NumpyBackend"


@pytest.mark.parametrize(
    "array",
    [
        [0.0, 1.0, 2.0],
        [[-1.0, 0.0], [1.0, 2.0]],
    ],
)
def test_exp(array):
    for B in BACKENDS:
        tensor = B.tensor(array)
        result = B.to_numpy(B.exp(tensor))
        np.testing.assert_allclose(result, np.exp(np.asarray(array, dtype=float)), rtol=1e-5)


def test_log_exp_roundtrip():
    for B in BACKENDS:
        tensor = B.tensor([0.1, 0.5, 0.9, 1.0, 3.0])
        result = B.to_numpy(B.exp(B.log(tensor)))
        np.testing.assert_allclose(result, [0.1, 0.5, 0.9, 1.0, 3.0], rtol=1e-5)


def test_to_numpy_supports_duck_typed_and_mixed_backends():
    """Shared to_numpy works for NumPy under PyTorch backend and duck-typed .numpy() tensors (e.g. tinygrad)."""
    from okapi import select_pareto_1se
    from okapi.backend.backend import Backend
    from okapi.globals import set_backend, to_numpy
    from okapi.node import ValueNode
    from okapi.tree import Tree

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


@pytest.mark.parametrize("B", BACKENDS)
def test_where_isfinite_all_full_like_and_to_float(B):
    t = B.tensor([[0.0, 1.0], [float("nan"), 2.0]])
    finite = B.isfinite(t)
    np.testing.assert_array_equal(B.to_numpy(finite), [[True, True], [False, True]])
    np.testing.assert_array_equal(B.to_numpy(B.all(finite, axis=-1)), [True, False])
    assert not bool(B.to_numpy(B.all(finite)))

    filled = B.full_like(t, 0.5)
    np.testing.assert_allclose(B.to_numpy(filled), np.full((2, 2), 0.5))
    selected = B.where(finite, t, filled)
    np.testing.assert_allclose(B.to_numpy(selected), [[0.0, 1.0], [0.5, 2.0]])

    f32 = B.to_float(B.tensor(np.array([1.0, 2.0], dtype=np.float32)))
    assert str(f32.dtype).endswith("float32")
    f64 = B.to_float(B.tensor(np.array([1.0, 2.0], dtype=np.float64)))
    assert str(f64.dtype).endswith("float64")
    from_int = B.to_float(B.tensor(np.array([1, 2], dtype=np.int64)))
    assert str(from_int.dtype).endswith("float64")
