# Core API

This section documents the core components of OKAPI.

## Okapi Class

The `Okapi` class is the main entry point for evolutionary model ensemble optimization.

```python
from okapi import Okapi
```

::: okapi.okapi.Okapi
    options:
      show_root_heading: false
      show_source: true

## Tree Class

The `Tree` class represents a computational tree structure for model ensemble composition.

```python
from okapi.tree import Tree
```

::: okapi.tree.Tree
    options:
      show_root_heading: false
      show_source: true

## Penalize uncertain improvements during search

Some programs beat the provider mean on a few unusually favorable examples. OKAPI can charge each program for the variability of its improvement while it is evolving. The training labels already used to score the population supply this estimate.

On each row, compute the arithmetic mean's loss minus the program's loss. Positive values favor the program. Average these paired differences and subtract `paired_z` times their sample standard deviation divided by the square root of the number of independent units. The arithmetic mean scores zero. A program with a constant positive gain keeps its full gain. A program with a variable gain receives a larger deduction.

This example uses single-column positive-class probabilities and binary labels. The loss callback returns one value per row.

```python
import numpy as np
from okapi import Okapi

def brier_rows(prediction, labels):
    return (prediction[:, 0] - labels.reshape(-1)) ** 2

model = Okapi(
    preds_source="fit/providers",
    gt_path="fit/labels.npy",
    population_size=4,
    population_multiplier=2,
    tournament_size=2,
    backend="numpy",
    paired_row_loss=brier_rows,
    paired_z=1.0,
    selection_fitness_decimals=None,
)
model.train(iterations=20)
```

The installed objective, `model.paired_fitness_(prediction, labels)`, returns a raw score in the loss's units. The solver maps this scalar to `0.5 + arctan(score) / pi` for its unit-interval proximity calculation. The map is fixed across generations. Set `paired_z=0` for a matched empirical-gain control. Omitting `paired_row_loss` runs ordinary OKAPI.

When rows share a subject, flight, or acquisition session, pass the unit IDs as `paired_groups`. The objective first averages within each group and gives each group equal weight. With one independent unit and a positive penalty, the objective assigns every program zero. Its standard error characterizes sampling variability of each fixed program. Searching many programs can still produce optimistic scores. Estimate the selected tree's performance on unused data.

To use the same objective for every trial of a parameterized native head or feature screen, bind a separate instance to each data split. The baseline prediction and candidate predictions must use the same row order, labels and native probability convention. Construct the baseline under the same task postprocessing used to evaluate the trees. Valid probability means must be preserved by that postprocessing.

```python
from okapi.node import ValueNode
from okapi.paired_fitness import PairedGainFitness, arithmetic_mean_tree
from okapi.pattern_logit import fit_pattern_tree

inputs = model.train_tensors
labels = model.gt_tensor
baseline = arithmetic_mean_tree(inputs).predict()
objective = PairedGainFitness(baseline, labels, brier_rows, z=1.0)
roots = [ValueNode(None, tensor, key) for key, tensor in inputs.items()]
tree, info = fit_pattern_tree(roots, labels, objective=objective)
```

## Select a frozen tree on fresh paired validation rows

For a family fixed using separate fit data, `model.select_tree_against_mean(validation_tensors, labels, row_loss)` compares the learned Pareto frontier with the native arithmetic mean. The return value contains a single fit-bound tree and a decision record. For candidates from multiple searches, call `okapi.mean_guard.select_tree_against_mean(candidates, fit_tensors, validation_tensors, labels, row_loss)`. For precomputed row losses use `okapi.mean_guard.select_against_mean(mean_losses, candidate_losses)`, with one row of the candidate matrix per program. The decision's `index` is the challenger position or `None` for the mean.

The selector subtracts each challenger's mean from its paired gains. For each draw it multiplies the centered gains by a random sign per independent unit, shared across programs, sums them and divides by the square root of `U × (U − 1)` for `U` independent units. It then takes the maximum across all challengers and zero. Sharing signs retains correlations among programs, including exact copies. The challenger with the greatest mean gain must strictly exceed the upper empirical 95th percentile of those maxima. Ties among challengers follow the supplied order. The defaults use 4,095 draws and seed zero. With fewer than eight independent units the selector keeps the mean. Set `groups` to aggregate dependent rows before the calculation. Specify `alpha`, `draws`, `seed`, and `min_units` before inspecting the validation results.

This multiplier approximation assumes independent units and finite-variance losses. Few units or highly skewed contrasts can make its threshold unreliable. Generating additional programs from the same validation data introduces selection that the threshold does not account for. Score the chosen tree on a separate test set.

## Separate breeding from incumbent replacement

A generation can propose children using its training population and then compare a fixed set of offers with the current deployment tree on fresh confirmation labels. This lets a child that fails to improve on the incumbent remain available as a parent when the breeding policy allows it.

`model.propose_offspring(count)` uses the current `model.population` and its aligned `model.fitnesses` from training. The method calls the native tournaments, crossover and structural and parameter mutation. It returns exactly one final product per requested slot, including duplicate programs and unchanged copies. Each entry contains the tree and the two indices drawn from the breeding population. A one-tree population can self. The recorded indices identify a mating. A crossover can copy a parent without introducing material from the other. The caller controls which parents and children survive to breed.

```python
from okapi.replacement import select_brier_replacement

# The training population already has its selection fitnesses. The incumbent
# is a frozen native Tree. Offer every slot, including duplicates.
offers = model.propose_offspring(12)
inc_prediction = incumbent.do_pred_on_another_tensors(current_tensors=block_inputs)
child_predictions = [
    offer.tree.do_pred_on_another_tensors(current_tensors=block_inputs)
    for offer in offers
]
decision = select_brier_replacement(
    inc_prediction, child_predictions, block_labels, alpha=0.05 / 6, rule="kl"
)
if decision.index is not None:
    incumbent = offers[decision.index].tree
```

In this example, prespecify six looks and use a fresh independent confirmation block for each look. Freeze the incumbent and all 12 offers before opening the block's labels. Each slot is charged one twelfth of that look's error allowance. The result's `eligible` tuple lists all candidates with strictly positive lower bounds. A strict breeding policy can admit those children. An open breeding policy can consider all children using training fitness. Keep evaluation of the deployed incumbent on a separate test set.

The selector accepts integer labels and one probability matrix per tree. For binary data a vector or single positive-class column is also supported. `gains`, `lower_bounds` and `margins` are in full Brier units, summing squared errors over all classes. The largest positive bound wins, with earlier slots breaking positive ties. A tie with the incumbent keeps it. Use `rule="raw"` for empirical gain alone and `rule="hoeffding"` for a bound based on the sum of squared row ranges.

The KL rule computes the smallest and largest possible gain on each row by considering every class label while holding both predictions fixed. Subtract each row's minimum. Rows with positive range are called active. Divide their offsets by the **largest** active-row range, giving independent bounded observations between zero and one. Their common bound permits different agreement probabilities across rows. At any positive exponent, convexity bounds each observation's exponential moment by the moment for a Bernoulli variable with the same mean. The arithmetic–geometric mean inequality then bounds the product by the moment of a binomial with the average mean. Inverting this one-sided KL-Chernoff bound at the allocated error level gives a lower bound on the mean normalized offset. Scaling back and restoring all row minima gives the lower bound on the challenger's fixed-design expected Brier gain.

For independent subjects with multiple dependent rows each, pass `groups=subject_ids`. The selector averages gains and endpoints within each subject and weights subjects equally. This coverage concerns new outcomes at the given provider inputs. An estimate of performance on new subjects or a shifted population requires separate data.

## Choose a configuration from the source prediction pool

`okapi.configuration` can learn a small decision tree for choosing a fusion procedure. Training the decision tree requires earlier **development banks**. For each bank, supply its training-pool fingerprint, the name of its scenario family, and the held-out loss of every available configuration on that bank. Each family contributes the same total weight, even if some have more repetitions. A leaf chooses the configuration with the lowest development loss among the banks that reached it. The root's action gives the best fixed choice over the same menu.

```python
from okapi.configuration import fit_configuration_policy, recommend_for_pool
from okapi.pool_diagnostics import pool_fingerprint

fingerprints = [
    pool_fingerprint(bank.fit_predictions, bank.fit_labels, groups=bank.fit_groups)
    for bank in development_banks
]
policy = fit_configuration_policy(
    fingerprints,
    losses_by_configuration,  # Each named vector has one held-out loss per bank.
    [bank.family for bank in development_banks],
)
decision = recommend_for_pool(new_predictions, new_labels, policy, groups=new_groups)
chosen_name = decision["action"]
print(decision["path"])
```

The application supplies and fits the procedure named by `chosen_name`. At recommendation time the only data inputs are source forecasts, source labels and optional source group IDs. The returned path records the measured feature value, split threshold and branch taken. The policy is JSON serializable. Loss scales matter because the default minimum split improvement is 0.001 in development-loss units. The default maximum depth is two. A split must leave at least four distinct development families and one eighth of its parent weight on each side.

Before reusing a policy, compare it with its best fixed configuration on independent banks, including families absent during policy fitting. Identical source forecasts and labels always produce the same recommendation, even when different target conditions would favor different procedures. The optional helper leaves the ordinary OKAPI training configuration unchanged.

## Fit a ranked-prefix arithmetic tree

`fit_brier_ranked_prefix` consumes labelled predictions and returns an ordinary OKAPI tree. It scores each provider by full-class Brier, ranks providers once and scores the average of the first one, two and so on. It keeps the prefix with the lowest training loss. Exact ties in provider loss preserve the input mapping order. Exact ties between prefixes select the shorter prefix. A pool of M providers needs 2M Brier evaluations.

```python
import numpy as np
from okapi.globals import set_backend, use_postprocessing_function
from okapi.ranked_prefix import fit_brier_ranked_prefix

set_backend("numpy")
providers = {
    "A": np.array([[0.1], [0.2], [0.9], [0.8]]),
    "B": np.array([[0.6], [0.6], [0.4], [0.4]]),
}
tree, info = fit_brier_ranked_prefix(providers, [0, 0, 1, 1])
print(info["selected_ids"])  # ('A',)
query = {"A": np.array([[0.3], [0.7]])}
with use_postprocessing_function(lambda p: p):
    probabilities = tree.do_pred_on_another_tensors(current_tensors=query)
```

For multiclass tasks, bind one `(rows, classes)` probability matrix per provider and use `okapi.functions.scale_vector_to_sum_1` as the tree's postprocessing function on replay. Binary positive-class matrices have shape `(rows, 1)` and use identity postprocessing. Fitting expands the binary predictions to both classes, floors probabilities at 1e-12 and renormalizes each row when calculating the Brier scores. The deployed tree computes the arithmetic mean of the selected operands. The ranking and prefix selection use the same source labels. When comparing this candidate with an evolved tree on held-out data, perform both steps only on the discovery rows first.

## Compare a provider's training loss across environments

Use `okapi.environment_stability.environment_screen` when training rows carry environment IDs, such as acquisition sites. A provider may score poorly at one site because its behavior changes there or because the site contains more cases of a type it usually finds difficult. Pass observed context IDs, such as acquisition regimes, to compare environments at a common mix of cases.

```python
from okapi.environment_stability import environment_screen

raw = environment_screen(train_predictions, train_labels, site_ids)
adjusted = environment_screen(
    train_predictions, train_labels, site_ids, contexts=regime_ids, mode="adjusted"
)
if adjusted["drop"] is not None:
    print("Provider with the largest discrepancy:", adjusted["drop"])
```

Inputs are aligned source probabilities with shape `(rows, providers, classes)`, integer class labels, and one ID per row for each supplied grouping. The raw score compares provider Brier losses across sites. The adjusted score estimates the mean loss in each site and context, then weights each site's context means by the same pooled training proportions. With site means μ and standard errors SE, each provider receives the largest value of `abs(μ[a] - μ[b]) - z * sqrt(SE[a]**2 + SE[b]**2)` over pairs of sites. The adjusted SE uses the sample variance in each cell divided by its size, combined with squared context weights. The calculation treats the weights as fixed and rows as independent. Searching over sites and providers means this score is a screening heuristic.

The function flags at most one provider. By default the largest score must uniquely exceed 0.10 Brier at `z=1.96`. Raw mode requires at least two rows per site. Adjusted mode requires at least eight rows in every site/context combination by default. A missing ID, insufficient coverage or an ambiguous outcome returns `drop=None` and a reason. The `environment_means` and `environment_se` tables use the first-observed environment order for rows and the original provider order for columns. The columns of `cell_counts` follow first-observed context order. The function returns a recommendation and leaves the source predictions untouched. Its scores describe variation in observed source performance. Identifying the cause of that variation or predicting its behavior at a new site requires additional evidence.

## Measure whether a provider can route among other providers

A provider can be weak on its own and still indicate which other provider handles a particular example well. `provider_use_evidence` measures both possibilities on held-out source rows.

```python
from okapi.provider_use import provider_use_evidence

evidence = provider_use_evidence(source_probabilities, source_labels, provider=2, fold_ids=source_folds)
print(evidence["direct_gain"], evidence["routing_gain"])
print(evidence["folds"][0]["rule"])
```

Each row provides class probabilities from the same ordered providers. A single probability channel denotes the positive binary class. The helper trains on each half in turn and accumulates paired, full-class Brier improvements on the opposite half. Positive `direct_gain` means the provider beat a constant forecast of classes' training frequencies. Positive `routing_gain` means that using the provider as a switch between other providers beat always using the best other provider identified on those training rows.

The switch sends rows at or below the training median to one side and rows above it to the other. Each side uses its lowest-training-Brier provider from the remaining pool. A binary switch uses the positive-class probability. For multiclass data the helper chooses the coordinate with lowest training Brier under that coordinate's fitted routing rule. Each training side must contain at least eight rows. Without an eligible split, the fixed comparator also supplies the routed predictions and that fold's routing gain is zero. A pool with no other provider returns `routing_gain=None`. These measurements test one kind of conditional use; other routing functions can behave differently.

Supply two preassigned fold IDs, one per source row, to keep each repeated subject or scene wholly in one half. The `fold` indices in the returned trace follow first occurrence of the supplied IDs. Without fold IDs the helper uses a seeded, approximately equal random partition of rows. Both aggregate gains weight individual held-out rows equally. The trace records data support and the fitted gate in each direction.

## Balance training case mix across environments

`case_mix_weights` estimates one training weight per existing row from its environment ID (such as a site) and observed context ID (such as an acquisition regime). An uncapped weight for a row in cell `(e,c)` is `p(e) * p(c) / p(e,c)` using the pooled training frequencies. When each cell has sufficient support, every site's weighted context proportions equal the original pooled proportions, and each site's total weight equals its row count.

```python
from okapi.case_mix import case_mix_weights

weights, support = case_mix_weights(site_ids, regime_ids, cap=3.0, min_cell=4)
print(support["reason"], support["effective_n"], support["final_max"])
```

A cap clips the raw ratios and then rescales the weights to mean one. This can reduce the influence of rare cases, change the achieved proportions and yield a final maximum above the pre-normalization cap. `effective_n` is Kish's effective sample size, `sum(weights)**2 / sum(weights**2)`. If an ID is missing, a grouping is constant or any cell has fewer than `min_cell` observations, the function returns a vector of ones and a reason. `cell_counts` gives observed environment-index, context-index and count triples in the order identified by `environment_ids` and `context_ids`. Missing pairs have zero support. `raw_max` only describes the ratios on observed cells. These weights describe the training distribution. They require an observed context whose balance matters to the task.

## Let a source diagnostic decide whether to balance case mix

`conditional_case_mix_weights` can activate case-mix weighting when one provider shows a loss discrepancy across observed training environments. The provider supplies evidence for a decision about row weights. Every provider and every source row remains eligible for training.

```python
from okapi.conditional_weighting import conditional_case_mix_weights

weights, trace = conditional_case_mix_weights(
    train_probabilities, train_labels, site_ids, context_ids,
    mode="replicated", strength=1.0, seed=19,
)
print(trace["gate_active"], trace["gate_provider"], trace["action"])
```

In `single` mode the adjusted environment screen compares provider Brier losses at common context proportions. It requires eight diagnostic observations in each site/context cell and one uniquely flagged provider at threshold 0.10 and z = 1.96. The `raw` gate compares the observed site means with the same threshold and z using the raw screen's two-row minimum per site.

In `replicated` mode the full adjusted screen must first flag a provider. Two diagnostic halves must each flag that same provider at threshold 0.05 and z = 1, with at least four observations per cell. On the full diagnostic subset, the procedure selects the pair of environments with the largest absolute difference in that provider's adjusted mean losses minus 1.96 times their joint standard error. It compares the same pair of environment IDs in each half and requires the signed differences to agree in direction with the full subset. The trace records the pair, signed differences, selected providers and half sizes.

Pass `diagnostic_indices` as distinct original row indices or a Boolean mask to restrict the screen, for example to one representative per training scene. To form the halves, the helper visits diagnostics in original row order and collects each environment/context cell in first-occurrence order. One seeded NumPy generator shuffles rows within each cell. Alternating assignment splits each cell as evenly as possible, with an odd cell's extra row alternating across cells. Both halves are then evaluated in original row order. The screen's uncertainty calculation assumes independent diagnostic observations.

After a gate passes, all source environment/context IDs enter the weight estimator. The helper tries uncapped ratios, then ratios capped at two, accepting the first with effective sample size at least 65% of the original row count. It requires four source rows in every cell. Weighting falls back to ones on insufficient support or effective size. For an accepted weight vector w, the final row weights are `1 - strength + strength * w`. A strength of zero yields ordinary uniform weights. `gate_provider` identifies the full-screen candidate even if replication fails; `gate_active` reports whether the evidence passed, and `action` records the selected weighting policy. The screen measures source performance variation and does not identify the optimal target distribution.
