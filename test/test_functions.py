"""Unit tests for postprocessing helper functions in okapi.functions."""

import numpy as np
import pytest

from okapi.functions import scale_vector_to_sum_1
from okapi.globals import evaluation_context


def test_scale_vector_to_sum_1_zero_mass_and_nonfinite_numpy():
    np_mixed = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)
    np_out = scale_vector_to_sum_1(np_mixed)
    assert np_out.dtype == np.float64
    np.testing.assert_allclose(np_out[0], np.full(3, 1.0 / 3.0), atol=1e-15)
    assert not np.all(np.isfinite(np_out[1]))
    np.testing.assert_allclose(np_out[2], np.array([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0]), atol=1e-15)


def test_scale_vector_to_sum_1_zero_mass_and_nonfinite_torch():
    torch = pytest.importorskip("torch")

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
