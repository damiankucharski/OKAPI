from okapi.globals import BACKEND as B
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
    t = B.to_float(tensor)
    n_classes = int(B.shape(t)[-1])
    row_sum = B.unsqueeze(B.sum(t, axis=-1), -1)
    finite_row = B.isfinite(row_sum) & B.unsqueeze(B.all(B.isfinite(t), axis=-1), -1)
    zero_mass = finite_row & (row_sum == 0)
    safe_sum = B.where(zero_mass, B.full_like(row_sum, 1.0), row_sum)
    scaled = t / safe_sum
    uniform = B.full_like(t, 1.0 / float(n_classes))
    return B.where(zero_mass, uniform, scaled)


def set_multiclass_postprocessing() -> None:
    """Configure the global postprocessing function for multiclass classification.

    Sets the global postprocessing to normalize tensor outputs so that they can be
    interpreted as probability distributions summing to 1 along the last axis.
    """
    set_postprocessing_function(scale_vector_to_sum_1)
