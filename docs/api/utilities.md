# Utilities API

Built-in fitness metrics, callbacks, Graphviz visualisation, postprocessing helpers, prediction shrinkage, and serialisation utilities.

## Fitness Functions

```python
from okapi.fitness import (
    accuracy_fitness,
    average_precision_fitness,
    roc_auc_score_fitness,
)
```

::: okapi.fitness
    options:
      show_source: true

## Callbacks

```python
from okapi.callback import (
    Callback,
    FitnessNoChangeEarlyStoppingCallback,
    MemoryCleanupCallback,
)
```

::: okapi.callback
    options:
      show_source: true

## Visualisation

```python
from okapi.draw import draw_tree
```

::: okapi.draw.draw_tree
    options:
      show_source: true

## Postprocessing Functions

```python
from okapi.functions import scale_vector_to_sum_1, set_multiclass_postprocessing
```

::: okapi.functions
    options:
      show_source: true

## Prediction Shrinkage

```python
from okapi.shrinkage import average_predictions, shrink_prediction
```

::: okapi.shrinkage
    options:
      show_source: true

## Other Utilities

```python
from okapi.utils import Pickle, first_uniques_mask, mark_paths
```

::: okapi.utils
    options:
      show_source: true
