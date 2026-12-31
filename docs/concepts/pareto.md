# Pareto Optimisation and Survival Selection

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">okapi.pareto</span>
  <span class="ok-badge ok-badge--id">okapi.population</span>
  <span class="ok-badge">Multi-Objective Survival</span>
</div>

<p class="ok-lead">How OKAPI combines multiple performance criteria with optional node count parsimony, extracts the first non-dominated front, and selects survivors using proximity to the metric-bound reference point.</p>

## Objective Formulation

Let $J_{\mathrm{perf}}$ denote the number of performance objectives supplied via `objective_functions`, each paired with a comparison direction (`maximize` or `minimize`) in `objectives`. For a fusion tree $\mathcal{T}$ evaluated on the validation set $\mathcal{D}_{\mathrm{val}}$, the performance vector is

$$
\mathbf{f}_{\mathrm{perf}}(\mathcal{T}; \mathcal{D}_{\mathrm{val}}) = \bigl(f_1(\mathcal{T}; \mathcal{D}_{\mathrm{val}}),\, \ldots,\, f_{J_{\mathrm{perf}}}(\mathcal{T}; \mathcal{D}_{\mathrm{val}})\bigr).
$$

When `minimize_node_count=True` (the default), total node count $n_{\mathcal{T}}$ (`tree.nodes_count`) is appended as an additional minimisation objective for dominance:

$$
\mathbf{f}_{\mathrm{OKAPI}}(\mathcal{T}; \mathcal{D}_{\mathrm{val}}) = \bigl(\mathbf{f}_{\mathrm{perf}}(\mathcal{T}; \mathcal{D}_{\mathrm{val}}),\, n_{\mathcal{T}}\bigr).
$$

Treating tree size as a separate objective exposes the trade-off between accuracy and compactness directly on the Pareto front, avoiding a fixed scalar penalty coefficient that would need tuning for every task.

The implementation constructs a fixed performance reference point $\mathbf{r}_{\mathrm{perf}}$ with coordinate `1` for every maximised objective and `0` for every minimised objective. Note that this assumes performance metrics lie on a `[0, 1]` scale (such as ROC-AUC, Average Precision, or Accuracy).

## Survival Selection

After deduplication and fitness evaluation (rounded to three decimal places), `choose_pareto_then_proximity` reduces the combined union of parents and offspring to exactly $N_{\mathrm{pop}}$ survivors:

1. Compute the first non-dominated subset $\mathcal{R}_1$ across all configured dominance objectives (including $n_{\mathcal{T}}$ when `minimize_node_count=True`).
2. **If $|\mathcal{R}_1| \ge N_{\mathrm{pop}}$:** sort $\mathcal{R}_1$ by unnormalised Euclidean distance of $\mathbf{f}_{\mathrm{perf}}$ to $\mathbf{r}_{\mathrm{perf}}$ and keep the $N_{\mathrm{pop}}$ closest trees.
3. **If $|\mathcal{R}_1| < N_{\mathrm{pop}}$:** retain every tree in $\mathcal{R}_1$, sort the remaining dominated individuals by Euclidean distance of $\mathbf{f}_{\mathrm{perf}}$ to $\mathbf{r}_{\mathrm{perf}}$, and take the closest $N_{\mathrm{pop}} - |\mathcal{R}_1|$ trees to fill the population.

Node count enters dominance only and is excluded from the Euclidean proximity distance (and from tournament selection). Separating the two avoids combining integer tree size and bounded `[0, 1]` metrics on a single arbitrary Euclidean scale.

<figure class="ok-figure" markdown="span">
  ![Survival selection using Pareto dominance and proximity to the fixed reference point](../assets/figures/pareto-selection.svg)
  <figcaption markdown="span"><strong>Survival selection using Pareto dominance.</strong> Blue points form the first non-dominated set in a two-objective maximisation space; grey points are dominated. When $|\mathcal{R}_1| > N_{\mathrm{pop}}$, the $N_{\mathrm{pop}}$ non-dominated points closest to the fixed reference point (dashed green circles) survive. When $|\mathcal{R}_1| < N_{\mathrm{pop}}$, all blue points survive and remaining slots are filled by proximity from the grey points. Structural size enters dominance only and is excluded from this Euclidean distance.</figcaption>
</figure>

## Comparison with NSGA-II

Unlike NSGA-II, OKAPI extracts only the first non-dominated layer rather than assigning ranks across successive fronts, and it truncates crowded fronts by proximity to $\mathbf{r}_{\mathrm{perf}}$ rather than by crowding distance. This concentrates the evaluation budget near jointly strong performance values, matching the goal of deploying one selected ensemble. In exchange, it can cover less of the extreme ends of the trade-off curve than crowding-based selection.

## Inspecting and Plotting the Front

After calling `engine.train(iterations=...)`, access the final non-dominated set and its performance vectors directly:

```python
import numpy as np
from okapi.pareto import maximize, minimize, plot_pareto_frontier

trees = engine.pareto_trees
fits = engine.pareto_fitnesses  # shape: (len(trees), J_perf)
sizes = np.array([t.nodes_count for t in trees], dtype=float)

# Choose either the highest-scoring tree or a smaller tree within a chosen tolerance.
best_score = fits[:, 0].max()
within_tol = [i for i, f in enumerate(fits[:, 0]) if f >= best_score - 0.005]
chosen_idx = min(within_tol, key=lambda i: trees[i].nodes_count)
chosen_tree = trees[chosen_idx]

# Plot a two-criterion front (Average Precision vs node count).
fig, ax = plot_pareto_frontier(
    np.column_stack([fits[:, 0], sizes]),
    objectives=(maximize, minimize),
    title="Final Pareto Front",
)
```

`plot_pareto_frontier` requires exactly two criteria and two corresponding directions (`maximize` or `minimize`).
