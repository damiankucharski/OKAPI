# Evolution & Heterogeneous Islands

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">okapi.okapi</span>
  <span class="ok-badge ok-badge--id">okapi.islands</span>
  <span class="ok-badge">Deterministic bloat caps</span>
</div>

<p class="ok-lead">How OKAPI represents ensemble programs, controls tree growth, deduplicates evolved trees, and coordinates specialized operator islands.</p>

## Tree Representation

Every candidate ensemble is a `Tree` rooted at a `ValueNode` (a base model's prediction tensor). Value nodes and operator nodes strictly alternate:

- A `ValueNode` with no children evaluates directly to its base model's tensor.
- A `ValueNode` with an `OperatorNode` child combines its own tensor (slot 0) with the evaluations of the operator's `ValueNode` children (slots $1 \dots K - 1$).
- Because children can themselves host deeper operator subtrees, OKAPI naturally composes hierarchical fusion pipelines (for example, a `FAR_THRESHOLD` switch routing between two calibrated `LOGIT_MEAN` committees).

## Deterministic Bloat Caps

Passing `max_depth` and/or `max_nodes` enforces hard structural caps **at generation time** rather than retrying after rejection:

- `Tree.legal_append_targets(max_depth, max_nodes)` precomputes only those attachment points that keep the offspring within budget.
- `crossover(..., max_depth, max_nodes)` samples uniformly from legal subtree pairs whose offspring both satisfy the caps.
- Setting both caps to `None` recovers uncapped evolution.

## Exact Structural Deduplication

Legacy string codes (`repr(tree)`) round continuous weights to 1 decimal place, causing distinct parameterizations to collide during deduplication. Enabling `use_structural_key=True` (always on in `HeterogeneousIslandOkapi`) uses `Tree.structural_key()`, an immutable tuple encoding node types, arities, leaf IDs, and full precision operator parameters.

## Heterogeneous Island Model

A large operator palette (11 operators) can dilute search on simple structural rules if every mutation must compete across all paradigms inside one small population. `HeterogeneousIslandOkapi` solves this by evolving specialized subpopulations in lockstep with periodic ring migration:

```mermaid
flowchart LR
    I0["Island 0: Calibrated & Additive<br/>MEAN, WEIGHTED_MEAN, LOGIT_MEAN,<br/>WEIGHTED_LOGIT_MEAN, CLASS_WEIGHTED_LOGIT"]
    I1["Island 1: Gates & Switches<br/>MEAN, MIN, MAX,<br/>FAR_THRESHOLD, CLOSE_THRESHOLD"]
    I2["Island 2: Dispersion & Hybrids<br/>MEAN, MIN, MAX, WEIGHTED_LOGIT_MEAN,<br/>THRESHOLDS, SPREAD_DAMPENED, PROB_XOR"]
    P["Unified Pareto Front (DOF)<br/>+ Paired 1-SE Selection"]

    I0 -->|"ring migration (top migration_count)"| I1
    I1 -->|"ring migration (top migration_count)"| I2
    I2 -->|"ring migration (top migration_count)"| I0
    I0 -.-> P
    I1 -.-> P
    I2 -.-> P
```

### Seeding & Single Model Preservation
Each island starts with singleton trees (one per distinct base model, capped at `population_size`) created by `Okapi.__init__`, then appends diverse shallow trees drawn strictly from its own palette (`_seed_island_population`, controlled by `n_seeds_per_island`, `max_wide_seed_inputs`, and `max_random_seed_inputs`). Single model trees always remain eligible on the Pareto front.

### Ring Migration & Budget Accounting
- Every `migration_interval` generations, each evaluated island exports its top `migration_count` Pareto trees (ranked via `sort_by_optimal_point_proximity`, supporting both `maximize` and `minimize` objectives) to the next island in the ring.
- `engine.total_evaluations` counts training evaluations across all islands, including memetic probes. The per-island counts in `engine.evaluations_per_island` sum to this total.

The evaluation cap is cumulative. If the first call stops after scoring one tree,
you can select that tree immediately. A later call with a larger cap finishes
scoring the remaining initial trees on that island before selecting parents.
For example, after `engine.train(1, max_evaluations=1)`, a call to
`engine.train(10, max_evaluations=100)` can spend up to 99 more evaluations.
Each call starts a new generation counter for migration, so splitting a run can
change its trajectory.

## Optional Elite Memetic Refinement

Setting `memetic_trials > 0` (default `0`) enables budgeted local parameter hill climbing at the end of each generation. Instead of spending evaluations on dominated offspring, OKAPI samples one parameterized tree uniformly from the current Pareto front and probes `memetic_trials` local perturbations across three mutation scales (`0.5x`, `1x`, `2.5x` of `mutation_strength`), charging every probe to `total_evaluations`.

!!! note "When to enable `memetic_trials`"
    Leave `memetic_trials=0` as the safest default when discrete topology discovery (such as `PROB_XOR`) is important under tight budgets. Enabling `memetic_trials=4..6` improves continuous calibration tasks and yields even more compact Pareto trees.
