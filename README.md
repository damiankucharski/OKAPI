# OKAPI

**Evolutionary ensemble model fusion through genetic programming, heterogeneous islands, and complexity aware Pareto selection.**

OKAPI evolves interpretable computational trees that combine probability predictions from multiple classification models. Rather than fitting an opaque dense meta learner across every available model, OKAPI searches directly over sparse tree structures and calibrated fusion operators, balancing predictive accuracy against both structural size and continuous degrees of freedom.

- **Documentation:** [https://damiankucharski.github.io/OKAPI/](https://damiankucharski.github.io/OKAPI/)
- **Companion benchmark:** [FusionBench](https://github.com/damiankucharski/fusionbench) (controlled prediction banks for diagnosing ensemble fusion)

---

## Key Capabilities

- **Interpretable fusion trees:** Leaves hold predictions from base models (`ValueNode`); internal nodes apply algebraic, probabilistic, or switching operators (`OperatorNode`), naturally selecting a sparse subset of models.
- **11 fusion operators:** Covers probability averaging (`MEAN`, `WEIGHTED_MEAN`), hard gates and cutoff switches (`MIN`, `MAX`, `CLOSE_THRESHOLD`, `FAR_THRESHOLD`), calibrated logit aggregation (`LOGIT_MEAN`, `WEIGHTED_LOGIT_MEAN` with intercept, `CLASS_WEIGHTED_LOGIT`), dispersion modulated pooling (`SPREAD_DAMPENED`), and parity (`PROB_XOR`).
- **Heterogeneous island evolution (`HeterogeneousIslandOkapi`):** Partitions additive/logit, gate/switch, and dispersion/XOR operators across specialized islands with periodic ring migration (`migration_count`) so large operator palettes do not dilute search on simpler rules.
- **Pareto & paired 1-SE selection (`select_pareto_1se`):** Tracks exact continuous degrees of freedom (`total_complexity = nodes_count + param_count`, with zero tunable hyperparameters) and selects compact Pareto trees directly on the fitting split without requiring an extra validation split.
- **O(1) streaming & dual backends:** Supports both NumPy and PyTorch with eager evaluation freeing and streaming reductions in O(1) memory (including Welford online mean and variance for dispersion pooling).

---

## Installation

Use Python 3.10 or later. The examples below use NumPy and work with the core installation.

```bash
git clone --branch dev https://github.com/damiankucharski/OKAPI.git
cd OKAPI
python -m pip install -e .
```

For the PyTorch backend and metrics such as Average Precision, install `python -m pip install -e ".[torch]"`.
For development with uv, run `uv sync --all-groups --all-extras` and use `uv run python`.

---

## Quickstart

Start with the [six-model example](docs/getting-started.md#1-prepare-fitting-and-test-predictions) or supply your own binary predictions.
Use one `[N, 1]` NumPy array of positive-class probabilities per model in `data/fit_preds/`.
Save the matching labels separately in `data/fit_gt.npy`. Keep rows aligned across models.
Use the same model filenames in `data/test_preds/`.

### Evolve on multiple islands

The default objective uses Average Precision. Here we explicitly maximize a score based on Brier loss, so the search and final selection both reward accurate probabilities. A perfect prediction has a score of 1.

```python
from okapi import HeterogeneousIslandOkapi
from okapi.selection import row_brier_loss


def brier_fitness(predictions, labels):
    return 1.0 - 0.5 * float(row_brier_loss(predictions, labels).mean())


engine = HeterogeneousIslandOkapi(
    preds_source="data/fit_preds/",
    gt_path="data/fit_gt.npy",
    objective_functions=(brier_fitness,),
    population_size=12,
    max_nodes=25,
    complexity_mode="dof",
    migration_interval=10,
    migration_count=1,
    backend="numpy",
    seed=0,
)
engine.train(iterations=40, max_evaluations=2400)
best_tree, diag = engine.select_pareto_tree(se_factor=1.0)
print(best_tree, diag["chosen_nodes"], diag["chosen_params"])
test_preds = best_tree.do_pred_on_another_tensors(preds_directory="data/test_preds/")
```

### Compare with one population

Reuse `brier_fitness` from the first example. The single population starts with one tree per selected model.
Choose a population size no larger than the number of available models and a tournament size no larger than the population.

```python
from okapi import Okapi
from okapi.operators import LOGIT_MEAN, MAX, MEAN, MIN, WEIGHTED_LOGIT_MEAN, WEIGHTED_MEAN

single = Okapi(
    preds_source="data/fit_preds/",
    gt_path="data/fit_gt.npy",
    objective_functions=(brier_fitness,),
    population_size=6,
    population_multiplier=2,
    tournament_size=3,
    allowed_ops=(MEAN, MIN, MAX, WEIGHTED_MEAN, LOGIT_MEAN, WEIGHTED_LOGIT_MEAN),
    max_nodes=25,
    use_structural_key=True,
    complexity_mode="dof",
    backend="numpy",
    seed=0,
)
single.train(iterations=50)
single_tree, single_diag = single.select_pareto_tree(se_factor=1.0)
single_test_preds = single_tree.do_pred_on_another_tensors(preds_directory="data/test_preds/")
```

For multiclass data, supply `[N, C]` probability matrices and integer labels in `[0, C - 1]`.
Import `scale_vector_to_sum_1` from `okapi.functions` and pass
`postprocessing_function=scale_vector_to_sum_1` to each engine to normalize multiclass outputs.

---

## Operator Overview

| Alias | Class | Continuous DOF (`param_count`) | Role |
| --- | --- | ---: | --- |
| `MEAN` | `MeanNode` | `0` | Equal weight probability average |
| `MIN` / `MAX` | `MinNode` / `MaxNode` | `0` | Conjunctive veto / disjunctive rescue |
| `PROB_XOR` | `ProbXorNode` | `0` | Exact probabilistic parity (XOR) |
| `CLOSE_THRESHOLD` / `FAR_THRESHOLD` | `CloseThresholdNode` / `FarThresholdNode` | `1` | Sample selection closest to / furthest from threshold $t$ |
| `LOGIT_MEAN` | `LogitMeanNode` | `2` | Scaled mean logit with additive shift |
| `SPREAD_DAMPENED` | `SpreadDampenedMeanNode` | `4` | Dispersion modulated logit gain (Welford O(1) streaming) |
| `WEIGHTED_MEAN` | `WeightedMeanNode` | $K - 1$ | Simplex probability average |
| `WEIGHTED_LOGIT_MEAN` | `WeightedLogitMeanNode` | $K + 1$ | Model logit weights with additive intercept |
| `CLASS_WEIGHTED_LOGIT` | `ClassWeightedLogitNode` | $K \cdot C$ (or $K + 1$) | Model and class logit weights for class specialists |

---

## Logging & Verification

OKAPI defaults to `OKAPI_LOG_LEVEL=WARNING` to avoid logging overhead inside the evolution loop. Override it via an environment variable when debugging:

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
- **License:** MIT License. See [LICENSE](LICENSE) for details.
