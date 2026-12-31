# Evolution and Pareto API

Population initialisation, tournament selection, type-constrained crossover, structural and parameter mutation, and Pareto survival helpers.

## Population Management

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

## Crossover and Tournament Selection

```python
from okapi.crossover import crossover, tournament_selection_indexes
```

::: okapi.crossover
    options:
      show_source: true

## Mutation Operators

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
