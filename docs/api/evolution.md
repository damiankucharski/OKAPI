# Evolution API

This section documents the evolutionary components of OKAPI.

## Population

Functions for initializing and managing populations of trees.

```python
from okapi.population import initialize_individuals, choose_n_best, choose_pareto, choose_pareto_then_sorted
```

::: okapi.population
    options:
      show_source: true

## Crossover

Functions for performing crossover between trees.

```python
from okapi.crossover import crossover, tournament_selection_indexes
```

::: okapi.crossover
    options:
      show_source: true

## Mutation

Functions for mutating trees.

```python
from okapi.mutation import append_new_node_mutation, lose_branch_mutation, new_tree_from_branch_mutation, get_allowed_mutations
```

::: okapi.mutation
    options:
      show_source: true

## Pareto Optimization

Functions for Pareto optimization and visualization.

```python
from okapi.pareto import paretoset, minimize, maximize, plot_pareto_frontier
```

::: okapi.pareto
    options:
      show_source: true

### Penalizing distance from a reference forecast during search

`PredictionPullBrier(reference, labels, strength=...)` from `okapi.prediction_pull`
is a maximizing objective for a single fixed classification fit. Pass it in
`objective_functions=(objective,)` with `objectives=(maximize,)`. Build the
reference from provider forecasts on the same fit rows, in the same order as
the native labels. With strength zero it returns ordinary Brier skill. Positive
strength adds a squared-distance penalty to the candidate's Brier loss.
Binary inputs may use the single positive-class channel. Multiclass inputs
use the full normalized distribution. Once the tree is selected it can predict
using just the providers in its own structure.

### Initializing a tree with a representative subset of providers

`sparse_mean_tree(tensors, k=None)` from `okapi.sparse_mean` accepts an
ordered mapping of provider IDs to aligned probability arrays. It returns a
native mean tree and the IDs in greedy selection order. Each addition
minimizes squared distance to the full arithmetic mean on the supplied rows.
Supply training predictions when using this as an evolutionary seed. The
default subset uses the ceiling of the square root of the provider count,
with at least two providers when available. For eight providers it uses
three. Tied distances follow mapping order. The resulting tree requires
only its selected inputs for prediction.

### Describing the fit bank before choosing a search configuration

`pool_fingerprint(predictions, labels, groups=None)` from `okapi.pool_diagnostics`
returns named numeric descriptors of one fusion-training bank. Supply probabilities
with axes example, provider, class, labels indexing the class axis, and optionally
one independent scene ID per example. A one-channel tensor supplies the positive
probability for binary classification. The function is invariant to provider
order and to consistent permutations of examples and classes. It uses equally
weighted rows and full-class Brier for all losses.

| Feature | Definition and interpretation |
| --- | --- |
| `disagreement` | Mean squared Euclidean distance of a provider's class probabilities from the arithmetic mean. This equals the average provider's Brier minus the mean forecast's Brier. |
| `quality_spread` | Population standard deviation of the providers' empirical Brier losses. |
| `gain_best` | Mean forecast's Brier minus the lowest provider Brier on the same rows. Comparing many providers can make this gain optimistic. |
| `residual_alignment` | Average off-diagonal cosine of the providers' residuals against the one-hot label, pooling rows and classes. Shared label noise contributes to this value. Zero-norm pairs and single-provider inputs contribute zero. |
| `effective_rank` | Participation ratio of the provider Gram matrix of forecasts centered on uniform probabilities, divided by provider count. Identical informative reports give 1/M, and entirely uniform reports give zero. |
| `local_complementarity` | Best fixed provider Brier minus the average rowwise best provider loss. This optimistic envelope measures opportunity including chance, and can be large even if the best provider on the next row is unpredictable. |
| `calibration_slope` | Least-squares slope of the one-hot outcomes projected onto the mean forecast's displacement from uniform. Values above one suggest underconfidence in this direction. The slope is clipped to [−4, 4] and defaults to one when the direction has negligible length. |
| `mean_brier` | Empirical loss of the arithmetic mean. |
| `gain_best_se` | Standard error of the observed paired best-provider gain, conditional on the fitted choice. Uses group sums when group IDs are supplied. Tied providers share weight. A single independent unit returns the sentinel zero. |
| `independent_units` | Number of unique groups, or row count if no IDs are given. Supply scene IDs when training rows from the same scene might share errors. |

```python
from okapi.pool_diagnostics import pool_fingerprint

summary = pool_fingerprint(fit_probabilities, fit_labels, groups=fit_scene_ids)
print(summary["quality_spread"], summary["disagreement"], summary["independent_units"])
```
