# Backends, Streaming Memory & Logging

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">okapi.backend</span>
  <span class="ok-badge ok-badge--green">O(1) peak memory</span>
</div>

<p class="ok-lead">Practical guidance on choosing between NumPy and PyTorch, keeping memory flat on wide trees, configuring multiclass postprocessing, and controlling log verbosity.</p>

## Choosing a Backend

OKAPI supports two tensor backends via `backend="numpy"` or `backend="torch"`:

- **NumPy (`backend="numpy"`):** Fastest for tabular/classification probability banks on CPU (`.npy` inputs), zero GPU transfer overhead, and ideal for multi-process sweeps (set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`).
- **PyTorch (`backend="torch"`):** Supports `.pt` tensors and GPU acceleration for large pixel-wise or dense segmentation prediction maps.

## O(1) Streaming Evaluation & Eager Cache Freeing

Evaluating wide trees naively by concatenating all $K$ input tensors into a `[K, N, ...]` array scales peak memory linearly with $K$. OKAPI avoids this through two mechanisms:

1. **Streaming reductions (`_stream_inputs()`):** `MeanNode`, `WeightedMeanNode`, `MinNode`, `MaxNode`, `LogitMeanNode`, `WeightedLogitMeanNode`, `ClassWeightedLogitNode`, `SpreadDampenedMeanNode` (via Welford's single-pass online mean/variance), and `ProbXorNode` all reduce inputs one tensor at a time in **O(1) peak memory**.
2. **Scoped eager cache freeing (`tree.predict(clear_cache=True)`):** During `tree.predict()`, intermediate `ValueNode.evaluation` buffers are cleared immediately after their parent operator consumes them, and computation runs under `no_grad` so no autograd graph is built.

Always prefer `tree.predict(clear_cache=True)` over accessing `tree.evaluation` directly during evaluation loops.

## Multiclass Postprocessing

Logit-space operators (`LOGIT_MEAN`, `WEIGHTED_LOGIT_MEAN`, `CLASS_WEIGHTED_LOGIT`, `SPREAD_DAMPENED`) output unnormalized positive scores $\exp(m)$ for multiclass inputs ($C > 2$). Pass `postprocessing_function=scale_vector_to_sum_1` so every operator output is renormalized onto the probability simplex:

```python
from okapi import HeterogeneousIslandOkapi
from okapi.functions import scale_vector_to_sum_1

engine = HeterogeneousIslandOkapi(
    preds_source="path/to/multiclass_fit_preds/",
    gt_path="path/to/multiclass_fit_gt.npy",
    postprocessing_function=scale_vector_to_sum_1,
    backend="numpy",
)
```

For binary single-channel inputs (`[N, 1]`), all built-in operators already emit valid probabilities in `[0, 1]`, so the default identity postprocessor is sufficient.

## Logging Control

OKAPI configures `loguru` at `WARNING` level by default to avoid inner-loop logging overhead during evolution. Override it with the `OKAPI_LOG_LEVEL` environment variable when inspecting detailed search traces:

```bash
OKAPI_LOG_LEVEL=INFO python run_experiment.py
OKAPI_LOG_LEVEL=DEBUG python run_experiment.py
```
