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
