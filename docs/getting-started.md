# Getting Started

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">OKAPI 2.1</span>
  <span class="ok-badge">Python 3.10+</span>
  <span class="ok-badge ok-badge--green">NumPy & PyTorch</span>
</div>

<p class="ok-lead">Install OKAPI, structure your base model prediction files, evolve a fusion tree, and deploy it on test data.</p>

## Installation

=== "uv (recommended)"

    ```bash
    git clone -b dev https://github.com/damiankucharski/OKAPI.git
    cd OKAPI
    uv sync --all-groups --all-extras
    ```

=== "pip (NumPy core)"

    ```bash
    git clone -b dev https://github.com/damiankucharski/OKAPI.git
    cd OKAPI
    pip install -e .
    ```

=== "pip (with PyTorch and torchmetrics)"

    ```bash
    git clone -b dev https://github.com/damiankucharski/OKAPI.git
    cd OKAPI
    pip install -e ".[torch]"
    ```

Use the `dev` branch (or tag `v2.1.0` once released) to obtain OKAPI 2.1. The core package runs on NumPy alone; install the `torch` extra when you need the PyTorch backend or `torchmetrics` based metrics such as Average Precision.

## Input Data Format

OKAPI operates directly on saved base model predictions and ground truth labels on the **fitting split** (for example, validation or cross validated predictions).

- **Binary classification:** each model file stores positive class probabilities of shape `[N, 1]` in `[0, 1]`; ground truth has shape `[N]` (or `[N, 1]`) with integer labels `{0, 1}`.
- **Multiclass classification:** each model file stores class probability vectors of shape `[N, C]` summing to `1` along the last axis; ground truth has shape `[N]` with integer class indices `0 .. C - 1`.
- **Supported `preds_source` layouts:**
  - a single directory containing one `.npy` (NumPy backend) or `.pt` (PyTorch backend) file per base model,
  - an explicit list of file paths (preserving model order), or
  - a list of shard directories whose files share the same model basenames (OKAPI concatenates each model across shards along the sample axis).

!!! tip "Multiclass postprocessing"
    Logit operators (`LOGIT_MEAN`, `WEIGHTED_LOGIT_MEAN`, `CLASS_WEIGHTED_LOGIT`, `SPREAD_DAMPENED`) emit unnormalized positive scores `exp(m)` for multiclass inputs and rely on the tree postprocessing function to renormalize onto the simplex. Pass `postprocessing_function=scale_vector_to_sum_1` (from `okapi.functions`) whenever `C > 2`.

## Complete Example

### 1. Prepare Fitting and Test Predictions

```python
from pathlib import Path
import numpy as np

fit_dir = Path("data/fit_preds")
test_dir = Path("data/test_preds")
fit_dir.mkdir(parents=True, exist_ok=True)
test_dir.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
y_fit = rng.integers(0, 2, size=256)
for i in range(6):
    p_fit = np.clip(np.where(y_fit == 1, 0.75, 0.25) + rng.normal(0, 0.15, 256), 0.02, 0.98)[:, None]
    p_test = np.clip(rng.uniform(0.1, 0.9, size=(512, 1)), 0.02, 0.98)
    np.save(fit_dir / f"model_{i}.npy", p_fit)
    np.save(test_dir / f"model_{i}.npy", p_test)

np.save("data/fit_gt.npy", y_fit)
```

### 2. Evolve with `HeterogeneousIslandOkapi`

```python
from okapi import HeterogeneousIslandOkapi
from okapi.pareto import maximize
from okapi.selection import row_brier_loss


def neg_half_brier(pred, gt) -> float:
    # Mapped to [0, 1] for proximity selection
    return 1.0 - 0.5 * float(row_brier_loss(pred, gt).mean())


engine = HeterogeneousIslandOkapi(
    preds_source=fit_dir,
    gt_path="data/fit_gt.npy",
    population_size=12,
    population_multiplier=2,
    tournament_size=3,
    objective_functions=(neg_half_brier,),
    objectives=(maximize,),
    max_nodes=25,
    migration_interval=10,
    migration_count=1,
    complexity_mode="dof",
    backend="numpy",
    seed=0,
)

engine.train(iterations=40, max_evaluations=2400)
```

### 3. Select a Final Tree and Predict on Test Data

```python
# Select the simplest Pareto tree within 1 paired SE of the best fitting Brier score
best_tree, diag = engine.select_pareto_tree(se_factor=1.0)
print(f"Chosen tree: {best_tree}")
print(f"Nodes: {diag['chosen_nodes']}, Continuous params: {diag['chosen_params']}")

# Evaluate on test predictions (from a directory or an in memory dict)
test_preds = best_tree.do_pred_on_another_tensors(preds_directory=test_dir)
```

### 4. Persist a Tree Architecture

```python
best_tree.save_tree_architecture("artifacts/best_ensemble.pkl")
loaded_tree, _ = best_tree.load_tree("artifacts/best_ensemble.pkl", test_dir)
reloaded_preds = loaded_tree.do_pred_on_another_tensors(preds_directory=test_dir)
```

In OKAPI 2.1, `save_tree_architecture` creates missing parent directories automatically (on older revisions, call `Path("artifacts").mkdir(parents=True, exist_ok=True)` beforehand). Built in postprocessors such as `scale_vector_to_sum_1` are stored by name; for custom Python callables, pass `postprocessing_function=...` when calling `load_tree` or `load_tree_architecture`.

## Single Population Usage

Use `Okapi` directly to evolve a single population with a custom set of operators.
Each initial tree uses a different model. With the six files created above, choose
`population_size=6` or fewer and keep `tournament_size` within that population.

```python
from okapi import Okapi
from okapi.operators import LOGIT_MEAN, MAX, MEAN, MIN, WEIGHTED_LOGIT_MEAN

single_engine = Okapi(
    preds_source=fit_dir,
    gt_path="data/fit_gt.npy",
    population_size=6,
    population_multiplier=2,
    tournament_size=3,
    objective_functions=(neg_half_brier,),
    objectives=(maximize,),
    allowed_ops=(MEAN, MIN, MAX, LOGIT_MEAN, WEIGHTED_LOGIT_MEAN),
    max_nodes=25,
    use_structural_key=True,
    complexity_mode="dof",
    backend="numpy",
    seed=0,
)
single_engine.train(iterations=40)
single_best, single_diag = single_engine.select_pareto_tree(se_factor=1.0)
```
