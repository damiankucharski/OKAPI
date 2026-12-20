# Pareto Fronts & Paired 1-SE Selection

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">okapi.population</span>
  <span class="ok-badge ok-badge--id">okapi.selection</span>
  <span class="ok-badge ok-badge--green">Zero extra validation splits</span>
</div>

<p class="ok-lead">How OKAPI measures model complexity across both tree structure and continuous operator parameters, and how it selects a final ensemble without requiring a fourth validation split.</p>

## Why Node Count Alone Is Not Enough

Classic OKAPI balanced predictive fitness solely against `tree.nodes_count`. Once expressive parameterized operators are introduced, structural size alone becomes blind to continuous degrees of freedom:

| Tree over 8 base models ($C = 9$ classes) | `nodes_count` | `param_count` | `total_complexity` |
| --- | ---: | ---: | ---: |
| `MeanNode` | `9` | `0` | `9` |
| `LogitMeanNode` | `9` | `2` | `11` |
| `WeightedLogitMeanNode` | `9` | `9` | `18` |
| `ClassWeightedLogitNode` | `9` | `72` | `81` |

Under `complexity_mode="nodes"`, all four trees share `nodes_count == 9`. If a 72 parameter `ClassWeightedLogitNode` beats an 8 parameter `WeightedLogitMeanNode` by noise on a small fitting split, it **dominates and evicts** the simpler head from the Pareto front.

## DOF Complexity (`complexity_mode="dof"`)

Every operator declares its exact free continuous parameter count via `param_count`, and every `Tree` exposes:

$$
\text{total_complexity}(T) = \text{nodes_count}(T) + \sum_{v \in \text{op_nodes}(T)} \text{param_count}(v).
$$

This MDL/DOF measure introduces **zero tunable hyperparameters**. With `complexity_mode="dof"` (default in `HeterogeneousIslandOkapi` and `select_pareto_1se`; optional in `Okapi` for backward compatibility):

1. During evolution (`choose_pareto`), simpler operators and heavier parameterized heads coexist along a clean 1D Pareto curve instead of evicting each other.
2. During final selection (`select_pareto_1se`), candidates are ordered from lowest to highest `total_complexity` before applying the paired SE test.

## Paired 1-SE Selection (`select_pareto_1se`)

For binary tasks, the default `row_brier_loss` expects the positive-class
probability in each row. It returns the sum over both classes,
$2(p_i - y_i)^2$. Values outside $[0, 1]$ raise `ValueError` beyond a
roundoff tolerance of $10^{-12}$. Convert logits to probabilities first,
or pass a `row_loss_fn` appropriate for your model output.

In practice, carving out yet another holdout split solely to choose one tree from the Pareto front shrinks the already scarce fitting set. Instead, `select_pareto_1se` uses the **existing fitting labels** with a paired standard error test:

1. Compute the sample loss vector $\ell_i(T)$ (Brier score by default, or any custom `row_loss_fn`) for every Pareto candidate $T$ on the $N$ fitting samples.
2. Identify the empirical minimum loss tree $T^\star = \arg\min_T \bar{\ell}(T)$.
3. Scan Pareto candidates from simplest to most complex (`complexity_mode="dof"` or `"nodes"`) and pick the **first** tree $T$ whose paired difference $d_i = \ell_i(T) - \ell_i(T^\star)$ satisfies:

$$
\bar{d} \le \text{se_factor} \cdot \frac{\operatorname{sd}(d)}{\sqrt{N}}.
$$

- Setting `se_factor=0.0` recovers the empirical minimum loss tree ($T^\star$).
- Setting `se_factor=1.0` (the default paired 1-SE rule) acts as a parsimony heuristic. In exploratory FusionBench ablations it reduced selected tree size by roughly 30 to 35% in nodes and 40% in continuous parameters, though exact reductions depend on the scenario, pool width, and sample size rather than forming a universal guarantee.

!!! warning "Interpretation limits"
    - **In sample reuse:** `select_pareto_1se` reuses the existing fitting labels after adaptive evolutionary search. The paired SE should therefore be interpreted as a parsimony heuristic rather than an unbiased out of sample confidence interval.
    - **Correlated rows:** The formula above divides by $\sqrt{N}$, assuming independent fitting samples. When observations are grouped (for example pixels or patches drawn from shared scenes), the independent unit is smaller than $N$, so row level SE underestimates uncertainty.
    - **Training objective vs. selection loss:** The evolutionary search optimizes `objective_functions` (for example normalized Brier fitness or AP), whereas `select_pareto_1se` scores candidates with `row_loss_fn` (Brier loss by default). Always state both objectives explicitly when reporting comparisons.

```python
best_tree, diag = engine.select_pareto_tree(se_factor=1.0)
print(diag)
# {
#   'best_idx': ..., 'best_nodes': ..., 'best_params': ..., 'best_complexity': ...,
#   'chosen_idx': ..., 'chosen_nodes': ..., 'chosen_params': ..., 'chosen_complexity': ...,
#   'paired_se': ..., 'se_factor': 1.0, 'complexity_mode': 'dof',
# }
```
