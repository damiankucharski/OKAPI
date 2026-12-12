# Evolution & Selection API

Evolutionary operators, Pareto frontier selection, and paired 1-SE model selection.

## Paired 1-SE Selection

```python
from okapi import select_pareto_1se
from okapi.selection import row_brier_loss
```

::: okapi.selection
    options:
      show_source: true

## Population & Pareto Survival

```python
from okapi.population import (
    choose_n_by_proximity,
    choose_pareto,
    choose_pareto_then_proximity,
    initialize_individuals,
)
```

::: okapi.population
    options:
      show_source: true

## Crossover

```python
from okapi.crossover import crossover, tournament_selection_indexes
```

::: okapi.crossover
    options:
      show_source: true

## Mutation

```python
from okapi.mutation import (
    append_new_node_mutation,
    get_allowed_mutations,
    lose_branch_mutation,
    mutate_parameters,
    new_tree_from_branch_mutation,
)
```

::: okapi.mutation
    options:
      show_source: true

## Pareto Helpers

```python
from okapi.pareto import maximize, minimize, paretoset, plot_pareto_frontier
```

::: okapi.pareto
    options:
      show_source: true
