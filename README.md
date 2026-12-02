# OKAPI

**Evolutionary ensemble model fusion through genetic programming, heterogeneous islands, and DOF-aware Pareto selection.**

OKAPI evolves interpretable computational trees that combine probability predictions from multiple classification models. Rather than fitting an opaque black-box meta-learner across every available model, OKAPI searches directly over sparse tree structures and calibrated fusion operators—balancing predictive accuracy against both structural size and continuous degrees of freedom.

- **Documentation:** [https://damiankucharski.github.io/OKAPI/](https://damiankucharski.github.io/OKAPI/)
- **Companion benchmark:** [FusionBench](https://github.com/damiankucharski/fusionbench) (controlled prediction banks for diagnosing ensemble fusion)

---

## Key Capabilities

- **Interpretable fusion trees** — Leaves hold base-model predictions (`ValueNode`); internal nodes apply algebraic, probabilistic, or switching operators (`OperatorNode`), naturally selecting a sparse subset of base models.
- **11 fusion operators** — Covers probability averaging (`MEAN`, `WEIGHTED_MEAN`), hard gates and cutoff switches (`MIN`, `MAX`, `CLOSE_THRESHOLD`, `FAR_THRESHOLD`), calibrated logit aggregation (`LOGIT_MEAN`, `WEIGHTED_LOGIT_MEAN` with intercept, `CLASS_WEIGHTED_LOGIT`), dispersion-modulated pooling (`SPREAD_DAMPENED`), and non-monotone parity (`PROB_XOR`).
- **Heterogeneous island evolution (`HeterogeneousIslandOkapi`)** — Partitions additive/logit, gate/switch, and dispersion/XOR operators across specialized islands with periodic ring migration (`migration_count`) so large operator palettes do not dilute search on simpler rules.
- **DOF-aware Pareto & paired 1-SE selection (`select_pareto_1se`)** — Tracks exact continuous degrees of freedom (`total_complexity = nodes_count + param_count`, zero tunable hyperparameters) and selects parsimonious Pareto trees directly on the fitting split without requiring an extra validation split.
- **O(1) streaming & dual backends** — Supports both NumPy and PyTorch with eager evaluation freeing and single-pass O(1) streaming reductions (including Welford online mean/variance for dispersion pooling).

---

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/damiankucharski/OKAPI.git
cd OKAPI
uv sync --all-groups --all-extras
```

Or with `pip`:

```bash
pip install -e .
```

---

## Quickstart

### Heterogeneous Islands + Paired 1-SE Selection (Recommended)

Save each base model's fitting-split predictions as a `.npy` (or `.pt`) array in a directory (shape `[N, 1]` for binary or `[N, C]` for multiclass), along with integer ground-truth labels:

```python
from okapi import HeterogeneousIslandOkapi
from okapi.functions import scale_vector_to_sum_1  # use for multiclass probability outputs

engine = HeterogeneousIslandOkapi(
    preds_source="path/to/fit_predictions/",
    gt_path="path/to/fit_labels.npy",
    population_size=12,
    max_nodes=25,
    complexity_mode="dof",      # accounts for nodes + continuous parameters
    migration_interval=10,
    migration_count=1,
    backend="numpy",
    seed=0,
)

engine.train(iterations=40, max_evaluations=2400)

# Select the most parsimonious Pareto tree within 1 paired SE on the fitting split
best_tree, diag = engine.select_pareto_tree(se_factor=1.0)
print(best_tree, diag["chosen_nodes"], diag["chosen_params"])

# Apply the evolved tree to held-out test predictions
test_preds = best_tree.do_pred_on_another_tensors(preds_directory="path/to/test_predictions/")
```

### Single-Population `Okapi`

```python
from okapi import Okapi
from okapi.operators import LOGIT_MEAN, MAX, MEAN, MIN, WEIGHTED_LOGIT_MEAN, WEIGHTED_MEAN

engine = Okapi(
    preds_source="path/to/fit_predictions/",
    gt_path="path/to/fit_labels.npy",
    population_size=12,
    population_multiplier=2,
    tournament_size=3,
    allowed_ops=(MEAN, MIN, MAX, WEIGHTED_MEAN, LOGIT_MEAN, WEIGHTED_LOGIT_MEAN),
    max_nodes=25,
    use_structural_key=True,
    complexity_mode="dof",
    backend="numpy",
    seed=0,
)

engine.train(iterations=50)
best_tree, diag = engine.select_pareto_tree(se_factor=1.0)
fit_preds = best_tree.predict(clear_cache=True)
```

---

## Operator Overview

| Alias | Class | Continuous DOF (`param_count`) | Role |
| --- | --- | ---: | --- |
| `MEAN` | `MeanNode` | `0` | Equal-weight probability average |
| `MIN` / `MAX` | `MinNode` / `MaxNode` | `0` | Conjunctive veto / disjunctive rescue |
| `PROB_XOR` | `ProbXorNode` | `0` | Exact probabilistic parity (non-monotone XOR) |
| `CLOSE_THRESHOLD` / `FAR_THRESHOLD` | `CloseThresholdNode` / `FarThresholdNode` | `1` | Per-sample selection closest to / furthest from threshold $t$ |
| `LOGIT_MEAN` | `LogitMeanNode` | `2` | Temperature-scaled mean logit with additive shift |
| `SPREAD_DAMPENED` | `SpreadDampenedMeanNode` | `4` | Dispersion-modulated logit gain (Welford O(1) streaming) |
| `WEIGHTED_MEAN` | `WeightedMeanNode` | $K - 1$ | Simplex-constrained probability average |
| `WEIGHTED_LOGIT_MEAN` | `WeightedLogitMeanNode` | $K + 1$ | Per-model logit weights with additive intercept |
| `CLASS_WEIGHTED_LOGIT` | `ClassWeightedLogitNode` | $K \cdot C$ (or $K + 1$) | Per-(model, class) logit weights for class specialists |

---

## Logging & Verification

OKAPI defaults to `OKAPI_LOG_LEVEL=WARNING` to avoid inner-loop logging overhead. Override via environment variable when debugging:

```bash
OKAPI_LOG_LEVEL=INFO python your_script.py
```

Run tests, linting, type checking, and docs locally:

```bash
make test
make ruff
make mypy
make serve_docs
```

---

## Paper & License

- **Paper:** *OKAPI: Automated Ensemble Design Through Genetic Programming*
- **License:** MIT License — see [LICENSE](LICENSE) for details.
