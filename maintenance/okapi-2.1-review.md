# OKAPI 2.1 review and regression cases

Reviewed [the 2.1 engine on dev](https://github.com/damiankucharski/OKAPI/commit/469ca62bc71e5c1dcedf85e43e83619329961cf7)
with [the documentation update](https://github.com/damiankucharski/OKAPI/commit/ee4eed11894ff0ae25d7d6ec1dd1eddb1831b2da).
The engine and tests match across those revisions. The default branch was still
[9871dac](https://github.com/damiankucharski/OKAPI/commit/9871dac460eb295a9935fd1d28acf2ea54bf7f73).
These are **open findings** at those revisions. The examples below describe the
observed behavior. A regression test should enforce the intended behavior.

Start with O1–O3. All three can produce a plausible score for an invalid prediction
or input. Keep search changes separate so any change to the Pareto front is measurable.

## O1 · A second engine can change a fitted tree

An unchanged binary mean tree returned `[0.3, 0.7]`. Creating a multiclass engine
with the documented normalization changed the binary predictions to `[1, 1]`.
This happens without training the second engine. The binary scores are each
divided by their own one-channel sum.

[Construction](../okapi/okapi.py#L103-L108) sets a process-wide postprocessor.
[MeanNode](../okapi/node.py#L311) reads that shared function at prediction time.
Only the [first island](../okapi/islands.py#L146-L165) receives the explicit settings.
FusionBench already scopes these settings in its adapter. The failure below uses
the native API directly.

Run in a fresh Python process from the reviewed checkout with the development
dependencies installed. This also exercises O2.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from okapi import HeterogeneousIslandOkapi
from okapi.functions import scale_vector_to_sum_1
from okapi.operators import MEAN, MIN
from okapi.selection import row_brier_loss

def fitness(p, y):
    return 1 - 0.5 * row_brier_loss(p, y).mean()

def engine(folder, inputs, y, op, **options):
    folder.mkdir()
    paths = []
    for i, x in enumerate(inputs):
        paths.append(folder / f"model_{i}.npy")
        np.save(paths[-1], x)
    np.save(folder / "gt.npy", y)
    return HeterogeneousIslandOkapi(
        paths, folder / "gt.npy", backend="numpy", seed=0,
        palettes=((op,),), objective_functions=(fitness,), **options
    )

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    a = engine(root / "a", [[[0.2], [0.6]], [[0.4], [0.8]]], [0, 1], MEAN)
    tree = next(t for t in a.islands[0].population if t.op_nodes)
    before = tree.predict(clear_cache=True).copy()
    y = np.arange(30) % 3
    x = [np.eye(3)[(y + i) % 3] for i in (1, 2)]
    b = engine(root / "b", x, y, MIN,
               postprocessing_function=scale_vector_to_sum_1)
    print(before.ravel(), tree.predict(clear_cache=True).ravel())
    b.train(1)
    selected, info = b.select_pareto_tree()
    print(info["chosen_mean_loss"], (~np.isfinite(selected.predict())).sum())
```

**Acceptance.** Predict A, create B, then predict A again with caches cleared.
Both A predictions must agree. Repeat in reverse order, across islands, after
copying or migrating a tree and after [saving and loading](../okapi/tree.py#L441-L456)
in a fresh process. Carry the evaluation context, including backend and
normalization, through these paths. Define how to supply a custom postprocessor
at load time and how to handle older saved trees.

## O2 · Selection can hide invalid probabilities

The two inputs to `MIN` above are valid disjoint one-hot forecasts. Their minimum
is a zero vector. [Normalization](../okapi/functions.py#L20) divides by zero.
In [row_brier_loss](../okapi/selection.py#L14-L26), the comparison with a NaN
row sum is false, so the loss uses a uniform distribution. Selection reported
Brier **0.6667** while **90 of 90** returned values were NaN.

**Acceptance.** Pick an explicit policy for a finite zero-mass vector, such as
a well-defined fallback in prediction or rejection of the candidate. Treat
nonfinite inputs and outputs as errors. Ensure scoring and inference see the
same probabilities. Check that the selected tree reproduces its reported loss
and each multiclass row is finite, nonnegative and sums to one. Exercise both
backends and the case where every candidate is rejected.

## O3 · A single label can silently supervise 100 rows

[Input validation](../okapi/okapi.py#L518-L545) accepts a one-dimensional label
array without comparing its length with the number of predictions. NumPy then
broadcasts a lone label in the binary loss.

Reproduce with two constant `(100, 1)` arrays filled with 0.48 and 0.52,
`y = np.array([1])`, a single `MEAN` palette, population 2, seed 4 and the
fitness above. After one iteration `select_pareto_tree(se_factor=0)` reported
0.4608. This should fail before evolution starts.

**Acceptance.** Validate the sample axis, task-specific shapes and class indices
before casting labels. Cover mismatches in each direction and a valid one-row
dataset. In [final selection](../okapi/selection.py#L55-L60), validate that a
custom loss returns one finite value per example.

## O4 · An evaluation budget can be exceeded

[Island training](../okapi/islands.py#L215-L223) checks the budget before a
whole iteration. Use the six fit arrays from [Getting Started](../docs/getting-started.md#L47-L65)
in numeric path order, the fitness above, default island settings, NumPy, seed 0,
40 iterations and a fresh engine for each cap.

| Requested | Training evaluations counted | By island |
| ---: | ---: | --- |
| 1 | 57 | 57, 0, 0 |
| 2400 | 2416 | 866, 712, 838 |

**Acceptance.** Decide whether `max_evaluations` is a hard limit. For a hard
limit, account for initialization, partial batches and memetic probes. Reject
infeasible budgets explicitly or return a valid partial result. For a soft
target, document the stopping boundary and report actual counts per island.
Account for final rescoring separately. Compare methods at measured cost.

## O5 · Rounding can remove a useful candidate before 1-SE

With the two constant predictors from O3, replace the labels with
`np.array([0, 1] * 50)`. Their mean predicts 0.50. The following comparison
keeps the candidates fixed and changes only the precision supplied to
[choose_pareto](../okapi/population.py#L99-L108).

| Fitness input | Node counts on front | Brier at 0-SE | Brier at 1-SE |
| --- | --- | ---: | ---: |
| 0.7496, 0.7496, 0.7500 | 1, 1, 3 | 0.5000 | 0.5008 |
| 0.750, 0.750, 0.750 | 1, 1 | 0.5008 | 0.5008 |

[Rounding before selection](../okapi/okapi.py#L243-L252) makes the larger tree
dominated. Final rescoring uses full precision on the survivors. The default
1-SE rule still chooses the simpler tree in both controls. This example
establishes a change in the front. It gives no estimate of a test-set gain.

**Acceptance.** Test full precision throughout initialization, evolution and
[local refinement](../okapi/okapi.py#L385-L387). Round for display, or document
an explicit tolerance if it is part of selection. Compare the same candidates
under both 0-SE and 1-SE before changing defaults.

## O6 · Reproduce the documented installation and interpretation

- [Installation](../docs/getting-started.md#L11-L27) clones the older default
  branch. Point readers to a revision containing 2.1. [Package metadata](../pyproject.toml#L1-L15)
  still reports 0.1.0 and a placeholder description. In a clean environment
  `pip install -e .` left `torch` missing at [import time](../okapi/fitness.py#L4).
  Resolve the runtime dependencies for NumPy and PyTorch, including
  `torchmetrics` for AP. Test wheel installation from outside the source tree.
- [Persistence](../docs/getting-started.md#L111-L138) assumes `artifacts/`
  exists. The separate single-population example requests 12 initial
  singletons from six files. The island example caps its initial size.
  Execute all examples in order from an empty directory, including reload.
- Explain that [LogitMeanNode](../okapi/node.py#L356-L390) reports two
  parameters but only applies `shift` in the binary branch. Describe the
  complexity proxy and its limitations. The [paired 1-SE rule](../docs/concepts/pareto-and-selection.md#L18-L50)
  reuses fitting labels after adaptive search. Document the independent unit
  for correlated rows and cite a reproducible comparison for the claimed
  size reductions. State the training objective and final loss separately.
- At review time 284 tests passed and one was skipped on 2.1. The strict
  MkDocs build stopped on 68 warnings, including unparsed parameter descriptions
  and missing type annotations. Recheck with `python -m pytest -q` and
  `python -m mkdocs build --strict` in the appropriate development environment.

For a downstream comparison, identify the engine class, objective, operator
palettes, actual evaluation count and final selection explicitly. The
[FusionBench adapter at review time](https://github.com/damiankucharski/fusionbench/blob/ca1696f053c0c1aee8e67a6fbfe7f6e0ffd0f3c0/fusionbench/methods/okapi.py#L192-L243)
uses a single population. Upgrading the installed package alone leaves that choice unchanged.
