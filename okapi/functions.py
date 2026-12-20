import numpy as np

from okapi.globals import set_postprocessing_function
from okapi.lib_types import Tensor


def scale_vector_to_sum_1(tensor: Tensor) -> Tensor:
    """Normalize a tensor so that each finite vector sums to 1 along the last axis.

    Finite rows whose sum equals zero are mapped to the uniform distribution ``1 / C``
    so disjoint zero-mass reductions remain valid probabilities. Nonfinite entries
    (``NaN`` or ``Inf``) are intentionally preserved so downstream validation detects
    them instead of silently masking invalid outputs.

    Args:
        tensor: Input tensor to normalize.

    Returns:
        Normalized tensor where each finite row sums to 1.
    """
    if tensor.__class__.__module__.startswith("torch"):
        import torch

        t = tensor.to(dtype=torch.float64) if not tensor.is_floating_point() else tensor
        n_classes = int(t.shape[-1])
        row_sum = t.sum(dim=-1, keepdim=True)
        safe_sum = torch.where(row_sum == 0, torch.ones_like(row_sum), row_sum)
        scaled = t / safe_sum
        uniform = torch.full_like(t, 1.0 / float(n_classes))
        is_finite = torch.isfinite(row_sum) & torch.all(torch.isfinite(t), dim=-1, keepdim=True)
        return torch.where(is_finite & (row_sum == 0), uniform, scaled)

    arr = np.asarray(tensor)
    n_classes = arr.shape[-1]
    rs = np.sum(arr, axis=-1, keepdims=True)
    finite_row = np.isfinite(rs) & np.all(np.isfinite(arr), axis=-1, keepdims=True)
    zero_mass = finite_row & (rs == 0)
    safe_sum_arr = np.where(zero_mass, 1.0, rs)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled_arr = arr / safe_sum_arr
    uniform_arr = np.full_like(arr, 1.0 / float(n_classes), dtype=np.result_type(arr, np.float64))
    return np.where(zero_mass, uniform_arr, scaled_arr)


def set_multiclass_postprocessing() -> None:
    """Configure the global postprocessing function for multiclass classification.

    Sets the global postprocessing to normalize tensor outputs so that they can be
    interpreted as probability distributions summing to 1 along the last axis.
    """
    set_postprocessing_function(scale_vector_to_sum_1)
