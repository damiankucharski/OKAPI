<div class="ok-hero" markdown="1">

# OKAPI

**Evolutionary ensemble model fusion through genetic programming, stateful fusion trees, and multi-objective Pareto optimisation.**

OKAPI evolves complete fusion schemas over stored predictions from a pool of trained base models. It balances predictive quality against structural complexity and evaluates candidates directly on validation tensors, separating base model training from ensemble search.

</div>

## Design Rationale

Consider a pool of $M_{\mathrm{pool}}$ trained base models $\{f_m\}_{m=1}^{M_{\mathrm{pool}}}$, each producing predictions of fixed shape on the validation set $\mathcal{D}_{\mathrm{val}}$. The space of nonempty subsets contains $2^{M_{\mathrm{pool}}}-1$ combinations, and each subset admits an unbounded set of hierarchical fusion structures before depth or size caps are imposed. Because OKAPI evaluates candidates using scalar objective values and requires no derivatives, it can optimise empirical rank metrics such as ROC-AUC and Average Precision directly alongside node count.

Four design choices shape the algorithm:

1. **Complete fusion schemas:** OKAPI evolves the computational graph that maps base model predictions to an ensemble output, including aggregation operators, hierarchical arrangement, and operator parameters.
2. **Implicit model selection:** Ensemble membership follows directly from the Value Nodes present in a tree. Models omitted from the tree are excluded from inference.
3. **Constructive growth:** Evolution starts from trees containing a single base model and introduces structural complexity through mutation and crossover. Every initial individual is a valid predictor.
4. **Pareto survival:** Predictive objectives and tree size enter dominance separately, avoiding a fixed scalar penalty coefficient and returning a set of Pareto-optimal candidates for selection after the search.

<figure class="ok-figure ok-figure--medium" markdown="span">
  ![Minimal OKAPI tree compared with a three-model Mean ensemble](assets/figures/tree-structure.svg)
  <figcaption markdown="span"><strong>Tree structure examples.</strong> <strong>(a)</strong> The simplest tree consists of a single Value Node representing one base model. <strong>(b)</strong> An ensemble of three Value Nodes combined by one Mean Operator Node. Blue and orange rounded rectangles denote Value Nodes and Operator Nodes, respectively, arranged in strict alternation.</figcaption>
</figure>

## Quickstart

Install OKAPI 2.0.0 from source (Python 3.10+):

```bash
git clone https://github.com/damiankucharski/OKAPI.git
cd OKAPI
uv sync --all-groups --all-extras
```

Evolve a depth-capped ensemble on stored validation predictions and inspect the resulting Pareto front:

```python
from okapi import Okapi
from okapi.fitness import average_precision_fitness
from okapi.pareto import maximize

engine = Okapi(
    preds_source="path/to/val_preds/",
    gt_path="path/to/val_gt.npy",
    population_size=6,
    population_multiplier=2,
    tournament_size=3,
    minimize_node_count=True,
    objective_functions=(average_precision_fitness,),
    objectives=(maximize,),
    max_depth=3,
    backend="numpy",
    seed=0,
)

engine.train(iterations=50)
best_idx = int(engine.pareto_fitnesses[:, 0].argmax())
best_tree = engine.pareto_trees[best_idx]
test_preds = best_tree.do_pred_on_another_tensors(preds_directory="path/to/test_preds/")
```

## Explore the Documentation

<div class="grid cards" markdown>

-   **Getting Started**

    ---

    Prepare aligned prediction files, run a complete evolution, apply multiclass normalisation or prediction shrinkage, and save or reload fitted trees.

    [:octicons-arrow-right-24: Getting Started](getting-started.md)

-   **Representation & Execution**

    ---

    Learn how alternating Value and Operator Nodes work, how in-place growth differs from standard GP, and how the `evaluation` accumulator executes from left to right.

    [:octicons-arrow-right-24: Representation & Execution](concepts/representation.md)

-   **Fusion Operators**

    ---

    Mathematical definitions for the six default probability operators and the two optional operators in log space (`LOGIT_MEAN` and `WEIGHTED_LOGIT_MEAN`).

    [:octicons-arrow-right-24: Fusion Operators](concepts/operators.md)

-   **Evolution & Bloat Control**

    ---

    The complete evolutionary loop, type-constrained crossover, structural and parameter mutations, deterministic depth and node caps, and prediction shrinkage.

    [:octicons-arrow-right-24: Evolution & Bloat Control](concepts/evolution.md)

-   **Pareto Optimisation**

    ---

    Multi-objective dominance with optional node count parsimony, proximity truncation to the reference point, and Pareto front visualisation.

    [:octicons-arrow-right-24: Pareto Optimisation](concepts/pareto.md)

-   **Backends, Memory & API**

    ---

    NumPy and PyTorch backends, streaming reductions, chunked threshold evaluation, callbacks, and complete API reference generated from source docstrings.

    [:octicons-arrow-right-24: Backends & Memory](guides/backends-and-memory.md)

</div>

## Research Background

OKAPI extends the stateful tree representation introduced in GIRAFFE (Kucharski et al., ICIP 2024) and applied to multi-cohort clinical ECG classification (Czerwiński et al., *npj Digital Medicine*, 2025). The version documented here (`v2.0.0`) corresponds to the stable algorithm studied in the doctoral dissertation *Automated Deep Ensemble Design in the Wild* (Silesian University of Technology, 2026).
