<div class="ok-hero" markdown="1">

# OKAPI

**Evolutionary ensemble model fusion through genetic programming, heterogeneous islands, and DOF-aware Pareto selection.**

Standard stacking meta-learners fit opaque dense models across every available base predictor, often overfitting small fitting splits or wasting inference budget on redundant models. **OKAPI** evolves compact, interpretable fusion trees directly over base-model probability predictions—combining algebraic, probabilistic, switching, and dispersion-aware operators while balancing predictive quality against both structural size and continuous degrees of freedom.

</div>

## Why Evolve Fusion Trees?

When combining predictions $\mathbf{p}_1, \dots, \mathbf{p}_M$ from an ensemble of classifiers, different failure modes call for fundamentally different rules: independent calibrated committees benefit from logit summation, miscalibrated detectors require per-model weights, correlated error blocs benefit from dispersion dampening, and conjunctive or disjunctive sensors need hard gates or switches.

OKAPI addresses these regimes within a single unified search framework:

- **Interpretable, sparse ensembles** — Trees explicitly show which base models participate and how their predictions interact, typically deploying less than half of the available model pool.
- **11 specialized fusion operators** — Spanning probability averaging, hard gates and cutoff switches, calibrated logit aggregation, per-class specialist routing, dispersion dampening, and probabilistic XOR.
- **Heterogeneous island search (`HeterogeneousIslandOkapi`)** — Separates additive/logit, gate/switch, and nonlinear/hybrid palettes onto distinct islands with periodic ring migration so rich operator sets do not dilute search on simpler structures.
- **DOF-aware Pareto & paired 1-SE selection** — Tracks exact continuous degrees of freedom (`total_complexity = nodes_count + param_count`, zero tunable hyperparameters) and selects parsimonious trees directly on the fitting split without requiring an extra validation split.
- **O(1) streaming on NumPy & PyTorch** — Single-pass streaming reductions and eager intermediate cache freeing keep peak memory flat as tree width grows.

## Quickstart

Install OKAPI (Python 3.10+) from source:

```bash
git clone https://github.com/damiankucharski/OKAPI.git
cd OKAPI
uv sync --all-groups --all-extras
```

Evolve a multi-island ensemble on fitting-split predictions and select a parsimonious tree with the paired 1-SE rule:

```python
from okapi import HeterogeneousIslandOkapi

engine = HeterogeneousIslandOkapi(
    preds_source="path/to/fit_predictions/",
    gt_path="path/to/fit_labels.npy",
    population_size=12,
    max_nodes=25,
    complexity_mode="dof",
    backend="numpy",
    seed=0,
)

engine.train(iterations=40, max_evaluations=2400)
best_tree, diag = engine.select_pareto_tree(se_factor=1.0)
test_preds = best_tree.do_pred_on_another_tensors(preds_directory="path/to/test_predictions/")
```

## Core Architecture

<div class="grid cards" markdown>

-   **Fusion Operators**

    ---

    Mathematical definitions, continuous degrees of freedom (`param_count`), and O(1) streaming behavior for all 11 built-in operators.

    [:octicons-arrow-right-24: Explore operators](concepts/operators.md)

-   **Evolution & Heterogeneous Islands**

    ---

    Tree representation, deterministic bloat caps (`max_depth`, `max_nodes`), exact `structural_key` deduplication, 3-island ring migration, and opt-in elite memetics.

    [:octicons-arrow-right-24: How search works](concepts/evolution-and-islands.md)

-   **Pareto Fronts & 1-SE Selection**

    ---

    Balancing empirical loss against `nodes_count + param_count` and selecting a final tree via paired 1-SE without a fourth validation split.

    [:octicons-arrow-right-24: Selection & complexity](concepts/pareto-and-selection.md)

-   **Backends & Streaming Memory**

    ---

    Choosing NumPy vs PyTorch, configuring multiclass postprocessing, controlling `OKAPI_LOG_LEVEL`, and understanding O(1) streaming evaluation.

    [:octicons-arrow-right-24: Performance guide](guides/backends-and-memory.md)

</div>

## Where to Go Next

| Goal | Page |
| --- | --- |
| Install OKAPI, format prediction arrays, and run your first evolution | [Getting Started](getting-started.md) |
| Inspect every fusion operator's formula and parameter count | [Fusion Operators](concepts/operators.md) |
| Understand islands, migration, bloat caps, and elite memetics | [Evolution & Islands](concepts/evolution-and-islands.md) |
| Learn how DOF complexity and paired 1-SE prevent overfitting | [Pareto & 1-SE Selection](concepts/pareto-and-selection.md) |
| Browse generated docstrings and signatures | [API Reference](api/core.md) |
| Benchmark fusion algorithms on controlled prediction banks | [FusionBench](https://damiankucharski.github.io/fusionbench/) |
