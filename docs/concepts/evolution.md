# Evolution and Bloat Control

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">okapi.okapi</span>
  <span class="ok-badge ok-badge--id">okapi.crossover</span>
  <span class="ok-badge ok-badge--id">okapi.mutation</span>
</div>

<p class="ok-lead">The evolutionary loop, variation operators, deterministic caps on tree depth and size, deduplication, and prediction shrinkage after the search.</p>

## Complete Evolutionary Loop

Each generation creates $\mu N_{\mathrm{pop}}$ crossover offspring, applies two independent mutation draws to each offspring (retaining the unmodified offspring alongside any mutated copy), deduplicates the union of parents and offspring, evaluates fitness on the validation set $\mathcal{D}_{\mathrm{val}}$, and reduces the combined pool back to $N_{\mathrm{pop}}$ survivors via Pareto dominance.

<figure class="ok-figure ok-figure--narrow" markdown="span">
  ![Flowchart of the complete OKAPI evolutionary loop](../assets/figures/evolutionary-loop.svg)
  <figcaption markdown="span"><strong>Complete OKAPI evolutionary loop.</strong> After initialisation from single-model trees, evolution iterates through tournament selection, subtree crossover, mutation, canonical string deduplication, fitness evaluation, and Pareto survival selection for at most $G_{\max}$ generations.</figcaption>
</figure>

## Initialisation and Parent Selection

1. **Population initialisation (`initialize_individuals`):** OKAPI constructs one depth-one tree (a single Value Node) for each distinct base model and selects $N_{\mathrm{pop}}$ of them uniformly at random without replacement. Consequently, `population_size` must satisfy $N_{\mathrm{pop}} \le M_{\mathrm{pool}}$.
2. **Tournament selection (`tournament_selection_indexes`):** For each parent, $k_{\mathrm{tour}}$ individuals are sampled without replacement from the current population. The individual with the smallest Euclidean distance to the fixed performance reference point $\mathbf{r}_{\mathrm{perf}}$ wins. Two independent tournaments select the two parents for crossover. Node count is excluded from the tournament distance, though it influences membership in the surviving population.

## Type-Constrained Subtree Crossover

Given two parent trees, `crossover` generates two offspring while preserving Value/Operator alternation:

1. If both parents contain at least one Operator Node, select the crossover node type (`value_nodes` or `op_nodes`) uniformly at random. Otherwise restrict selection to `value_nodes`.
2. Sample one node of the chosen type from each parent (uniformly when uncapped, or from cap-legal pairs when `max_depth` or `max_nodes` is set).
3. Copy and swap the subtrees rooted at the selected nodes between deep copies of the parents.

Crossover repeats until the temporary offspring population holds $\mu N_{\mathrm{pop}}$ trees.

<figure class="ok-figure ok-figure--medium" markdown="span">
  ![Subtree crossover swapping two Value-rooted subtrees in OKAPI](../assets/figures/crossover.svg)
  <figcaption markdown="span"><strong>Subtree crossover in OKAPI.</strong> <strong>(a)</strong> and <strong>(b)</strong> show parent trees with selected subtrees rooted at Value Nodes (dashed borders). <strong>(c)</strong> and <strong>(d)</strong> show the offspring after swapping those subtrees. Exchanging nodes of matching type preserves strict alternation.</figcaption>
</figure>

## Mutation Operators

After crossover, every offspring undergoes two independent mutation draws, each with probability $P_m = 0.1$:

1. **Structural mutation:** selects one operator uniformly from the subset whose preconditions hold (`get_allowed_mutations`).
2. **Parameter perturbation (`mutate_parameters`):** perturbs the parameters of every parameterised Operator Node in the tree, scaled by `mutation_strength` ($\sigma_m$).

Because both draws are independent, one offspring can undergo structural change, parameter perturbation, or both. When either draw triggers, the mutated tree is appended to the candidate pool while the original offspring is retained.

- **Append Node (`append_new_node_mutation`):** adds a randomly chosen base model beneath a legal attachment point. Attaching to a Value Node inserts a randomly chosen Operator Node plus the new Value Node (depth $+2$, nodes $+2$). Attaching to an Operator Node adds the Value Node directly as another child (depth $+1$, nodes $+1$).
- **Prune Branch (`lose_branch_mutation`):** removes an internal non-root, non-leaf node and its subtree. If a removed Value Node was its parent Operator Node's only child, that Operator Node is removed recursively. Requires at least three nodes.
- **New Tree from Branch (`new_tree_from_branch_mutation`):** promotes a randomly selected non-root Value Node and its subtree into a standalone tree. Requires at least two Value Nodes.

<figure class="ok-figure" markdown="span">
  ![The three structural mutation operators in OKAPI](../assets/figures/mutations.svg)
  <figcaption markdown="span"><strong>Structural mutation operators.</strong> <strong>(a)</strong> Append Node inserts an Operator and Value branch below an existing node. <strong>(b)</strong> Prune Branch removes an internal branch (dashed red nodes). <strong>(c)</strong> New Tree from Branch promotes a Value-rooted subtree (yellow) into a new individual.</figcaption>
</figure>

## Deterministic Structural Caps

In addition to the parsimony objective, `Okapi` accepts optional hard caps on tree depth (`max_depth`, $d_{\max}$) and total node count (`max_nodes`, $n_{\max}$). Depth counts node levels with the root Value Node at level `1`, so a `value -> op -> value` tree has depth `3` and each additional nested level adds `2`.

A cap of `max_depth=3` restricts the tree to one layer of Operator Nodes beneath the root while leaving width unconstrained: the root can still accumulate multiple sibling operator branches and each operator can combine arbitrarily many child models.

Both caps are enforced deterministically at generation time with no retry loops or fallback parent copies:

- **`Tree.legal_append_targets(max_depth, max_nodes)`** returns only attachment points where appending keeps the tree within both caps. `get_allowed_mutations` omits `append_new_node_mutation` only when this list is empty.
- **`_legal_crossover_pair`** computes offspring depths and node counts analytically from per-node heights and sizes, then samples uniformly from pairs whose both offspring respect both caps. The root Value Node pair is always legal, so crossover always produces valid progress.
- When both `max_depth` and `max_nodes` are `None`, the engine takes the original uniform `get_random_node` draw, producing bit-for-bit identical trajectories for a given seed.

## Deduplication and Fitness Rounding

Before fitness evaluation, the union of parents and offspring is deduplicated using each tree's canonical breadth-first string representation (`repr(tree)`). Value Nodes encode their model ID (`VN[model_id]`), parameter-free operators encode their name (`MN`, `MIN`, `MAX`), and parameterised operators include parameter values rounded to one decimal place (for example `LMN[1.0,0.0]`, `WLMN[1.0,1.0]`, `THCLOSE[0.5]`).

After evaluating all objectives on the deduplicated union, OKAPI rounds fitness vectors to three decimal places before tournament selection and Pareto dominance. This dampens numerical noise and allows a smaller tree with identical rounded performance to dominate a larger tree.

## Reference Hyperparameters

| Symbol | Argument in `Okapi` | Default / typical value | Description |
| --- | --- | --- | --- |
| $N_{\mathrm{pop}}$ | `population_size` | $\le M_{\mathrm{pool}}$ | Survivor population size |
| $\mu$ | `population_multiplier` | `2` | Crossover offspring generated as a multiple of $N_{\mathrm{pop}}$ |
| $k_{\mathrm{tour}}$ | `tournament_size` | `5` ($\le N_{\mathrm{pop}}$) | Number of candidates per tournament |
| $P_m$ | fixed (`tree.mutation_chance`) | `0.1` | Probability of each mutation draw per offspring |
| $\sigma_m$ | `mutation_strength` | `0.1` | Base scale of Gaussian parameter perturbation |
| $\Psi$ | `allowed_ops` | 6 default operators | Allowed Operator Node classes |
| $d_{\max}$ | `max_depth` | `None` (often `3` or `5`) | Optional hard cap on tree depth (levels, root = 1) |
| $n_{\max}$ | `max_nodes` | `None` | Optional hard cap on total node count |
| $G_{\max}$ | `iterations` in `train()` | `50`–`100` | Maximum number of generations |
| $f_1, \ldots, f_{J_{\mathrm{perf}}}$ | `objective_functions` | `(average_precision_fitness,)` | Performance objective callables |
| $n_{\mathcal{T}}$ | `minimize_node_count` | `True` | Include total node count as a minimisation objective |

## Prediction Shrinkage After the Search

`okapi.shrinkage` provides standalone utilities for blending a selected tree's predictions with a reference prediction (for example, the equal-weight mean across the full base model pool) after evolution finishes:

$$
\hat{\mathbf{p}}_{\alpha} = (1 - \alpha) \, \hat{\mathbf{p}}_{\mathrm{tree}} + \alpha \, \hat{\mathbf{p}}_{\mathrm{ref}}, \qquad \alpha \in [0, 1].
$$

Setting `alpha=0.0` retains the evolved tree unchanged, while `alpha=1.0` returns the reference prediction. Because `shrink_prediction` operates purely on prediction tensors, it introduces no new node type and works identically for NumPy arrays and PyTorch tensors. When deploying a shrunken predictor, every base model referenced by the reference ensemble must also be evaluated at inference time.
