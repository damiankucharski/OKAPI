# Backends, Memory Management, and Callbacks

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">okapi.backend</span>
  <span class="ok-badge ok-badge--id">okapi.callback</span>
  <span class="ok-badge ok-badge--green">Streaming Reductions</span>
</div>

<p class="ok-lead">Selecting between NumPy and PyTorch backends, bounding peak memory on large tensors, extending evolution with callbacks, and controlling reproducibility and logging.</p>

## Tensor Backends

OKAPI routes tensor operations through `BackendInterface` (`okapi/backend/backend_interface.py`), exposed globally via `okapi.globals.BACKEND`. Two implementations ship with version 2.0.0:

- **NumPy (`backend="numpy"`):** loads `.npy` and `.npz` files and runs on CPU. Prefer this backend for tabular and classification probability banks where tensors fit comfortably in host memory.
- **PyTorch (`backend="torch"` or `"pytorch"`):** loads `.pt` and `.pth` files via `torch.load(..., map_location=DEVICE)` and supports GPU acceleration when `DEVICE` is set (for example `DEVICE=cuda`).

Select the backend once at the start of the program (via `backend=` on `Okapi`, `set_backend(...)`, or the `BACKEND` environment variable), before constructing trees or loading prediction tensors.

To add another numerical framework, subclass `BackendInterface`, implement its static tensor primitives (`tensor`, `concat`, `mean`, `max`, `min`, `sum`, `argmax`, `argmin`, `to_numpy`, `clip`, `log`, `exp`, `to_float`, `shape`, `reshape`, `squeeze`, `unsqueeze`, `load`, `clone`, `to_device`, `arange`, `minimum`, `maximum`, `no_grad`), and register it in `Backend.set_backend`.

## Memory Efficiency

Three layered mechanisms keep peak memory bounded for large populations and dense segmentation tensors:

1. **No autograd graph (`B.no_grad()`):** `Tree.predict()` and the built-in metrics in `okapi.fitness` run under `B.no_grad()` (`torch.no_grad()` on PyTorch, `nullcontext()` on NumPy), preventing autograd graph construction even when loaded tensors carry `requires_grad=True`.
2. **Eager freeing of intermediate caches:** `Tree.predict(clear_cache=True)` enables a scoped flag (`Node._EAGER_FREE_EVALS`) that clears each child `ValueNode.evaluation` cache immediately after its parent operator consumes it. Base prediction tensors stored in `ValueNode.value` are never modified. Peak cache memory therefore scales with tree depth rather than total node count.
3. **Streaming and chunked reductions:** `MeanNode`, `WeightedMeanNode`, `MinNode`, `MaxNode`, `LogitMeanNode`, and `WeightedLogitMeanNode` consume parent and child tensors incrementally through `_stream_inputs()`, avoiding a stacked `(A, ...)` intermediate buffer. On PyTorch, `ThresholdNode` processes columns in chunks via `_op_torch_chunked`, controlled by the `OKAPI_THRESHOLD_CHUNK_SIZE` environment variable (default `262144`).

In evaluation loops and custom fitness functions, prefer `tree.predict(clear_cache=True)` over reading `tree.evaluation` directly.

## Callbacks

Pass an iterable of `Callback` instances to `Okapi(..., callbacks=[...])` to observe or modify evolution at four hook points:

- `on_evolution_start(okapi)`
- `on_generation_start(okapi)`
- `on_generation_end(okapi)`
- `on_evolution_end(okapi)`

Two built-in callbacks are provided in `okapi.callback`:

- **`FitnessNoChangeEarlyStoppingCallback(n_iterations=5)`:** sets `okapi.should_stop = True` if population fitnesses remain close to the initial snapshot for `n_iterations` consecutive generations.
- **`MemoryCleanupCallback(gc_every_n_generations=1, clear_cuda_cache=True)`:** runs Python garbage collection and optionally calls `torch.cuda.empty_cache()` at the configured interval.

```python
from okapi import Okapi
from okapi.callback import FitnessNoChangeEarlyStoppingCallback, MemoryCleanupCallback

callbacks = [
    FitnessNoChangeEarlyStoppingCallback(n_iterations=10),
    MemoryCleanupCallback(gc_every_n_generations=5, clear_cuda_cache=True),
]
```

## Reproducibility and Logging

Pass an integer `seed` to `Okapi` to seed NumPy's random generator before population initialisation and variation. Given identical inputs, configuration, software versions, deterministic backend operations, and seed, the evolutionary trajectory is reproducible.

OKAPI uses `loguru` with default level `INFO`. Set `OKAPI_LOG_LEVEL` to change verbosity:

```bash
OKAPI_LOG_LEVEL=WARNING python run_experiment.py
OKAPI_LOG_LEVEL=DEBUG python run_experiment.py
```
