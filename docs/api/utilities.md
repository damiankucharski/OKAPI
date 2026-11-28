# Utilities API

This section documents the utility components of OKAPI.

## Fitness Functions

Functions for evaluating the fitness of trees.

```python
from okapi.fitness import average_precision_fitness, roc_auc_score_fitness
```

::: okapi.fitness
    options:
      show_source: true

## Callbacks

The callback system allows customizing the evolutionary process.

```python
from okapi.callback import Callback
```

::: okapi.callback.Callback
    options:
      show_source: true

## Visualization

Functions for visualizing trees.

```python
from okapi.draw import draw_tree
```

::: okapi.draw.draw_tree
    options:
      show_source: true

## Postprocessing Functions

Functions for postprocessing tree outputs.

```python
from okapi.functions import scale_vector_to_sum_1, set_multiclass_postprocessing
```

::: okapi.functions
    options:
      show_source: true

## Other Utilities

Additional utility functions.

```python
from okapi.utils import Pickle, first_uniques_mask
```

::: okapi.utils
    options:
      show_source: true

## Gain across four fit folds

`okapi.fold_gain.FoldGain` scores a candidate against one fixed anchor using paired per-observation losses. Each independent group, such as a scene, stays in one fold. The seeded assignment shuffles the sorted group IDs and deals them round robin to four folds. For independent observations, supply one group ID per row. At least four groups are required.

For a full-class Brier score, form one loss per row by summing squared probability errors over classes. Supply both the anchor and candidate losses in the same row order. For each fold the gain is the ordinary mean of anchor loss minus candidate loss, so groups with more rows contribute more weight within that fold. `robust_gain` is the second smallest of the four gains, the improvement reached in at least three folds. `pooled_gain` is the mean over all rows. Native `fitness` is `1 - 0.5 * (anchor_mean - robust_gain)` and can fall outside the unit interval.

```python
import numpy as np
from okapi.fold_gain import FoldGain

def brier_rows(probabilities, labels):
    target = np.eye(probabilities.shape[1])[labels]
    return np.square(probabilities - target).sum(axis=1)

# All arrays in this example contain fit rows only.
criterion = FoldGain(brier_rows(anchor_p, labels), scene_ids, group_seed=seed)
result = criterion.score(brier_rows(candidate_p, labels))
```

In the scene-fold experiment the caller chooses the anchor from the actual initialized provider singletons and the arithmetic mean. It minimizes full-precision pooled fit Brier and resolves ties by fewer tree nodes, then initialization order. The same anchor and partition score all later candidate trees. Stock OKAPI uses its usual fitness unless a caller explicitly uses this utility.

Each fold receives predictions from the same candidate trained or searched on the fit rows. This empirical screening rule requires a row-decomposable loss and supplies no statistical confidence bound. Deployment uses the single selected tree on fresh inputs. Joint metrics such as pooled F1 have no equivalent per-row additive input here.
