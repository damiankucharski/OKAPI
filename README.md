# OKAPI

OKAPI is a genetic programming library that evolves fusion schemas for deep learning ensembles. Given a pool of trained base models and their stored prediction tensors, it searches for an alternating tree of Value Nodes and Operator Nodes that optimises predictive performance together with optional structural parsimony.

Because base model predictions are computed once and stored before the evolutionary loop begins, OKAPI separates the training of neural networks from the search for an ensemble rule. Each evolved tree implicitly selects a subset of base models: models absent from its Value Nodes are excluded from inference.

- **Documentation:** [https://damiankucharski.github.io/OKAPI/](https://damiankucharski.github.io/OKAPI/)
- **Release:** `v2.0.0` (stable release on `main`)

## Key Properties

- **Alternating stateful trees:** Value Nodes retain base model predictions and an `evaluation` accumulator field. Operator Nodes read their parent and child evaluations from left to right and update the parent accumulator in place.
- **Reference and log-space operators:** Six default operators cover averaging (`MEAN`, `WEIGHTED_MEAN`), extrema (`MIN`, `MAX`), and threshold switching (`CLOSE_THRESHOLD`, `FAR_THRESHOLD`). Two optional operators (`LOGIT_MEAN`, `WEIGHTED_LOGIT_MEAN`) combine probabilities in log-odds space.
- **Deterministic bloat control:** Optional hard caps on tree depth (`max_depth`) and total node count (`max_nodes`) are enforced during variation by selecting only legal crossover pairs and legal attachment points. Uncapped runs preserve the original uniform selection behaviour.
- **Pareto survival selection:** Performance objectives and optional node count enter dominance separately. Truncation and fill use Euclidean distance to the fixed reference point defined by the metric bounds.
- **Prediction shrinkage helpers:** `okapi.shrinkage` provides `shrink_prediction` and `average_predictions` for blending an evolved tree with a reference ensemble after the search.
- **Dual backends and streaming reductions:** Tensor operations run through NumPy or PyTorch backends. Mean, weighted mean, minimum, maximum, and log-space operators stream inputs incrementally, and `Tree.predict(clear_cache=True)` frees intermediate caches under `no_grad`.

## Installation

OKAPI requires Python 3.10 or later. In version 2.0.0, `okapi.fitness` imports PyTorch and `torchmetrics`, so install the project dependencies with `uv` or ensure both packages are available in your environment.

With `uv` (recommended):

```bash
git clone https://github.com/damiankucharski/OKAPI.git
cd OKAPI
uv sync --all-groups --all-extras
```

With `pip`:

```bash
git clone https://github.com/damiankucharski/OKAPI.git
cd OKAPI
pip install -e .
```

## Quickstart

Store one aligned prediction array per base model inside a directory (for example `data/val_preds/model_0.npy`, shape `[N, 1]` for binary classification or `[N, C]` for multiclass classification) and the matching ground truth labels in `data/val_gt.npy`.

```python
from okapi import Okapi
from okapi.fitness import average_precision_fitness
from okapi.operators import (
    CLOSE_THRESHOLD,
    FAR_THRESHOLD,
    LOGIT_MEAN,
    MAX,
    MEAN,
    MIN,
    WEIGHTED_LOGIT_MEAN,
    WEIGHTED_MEAN,
)
from okapi.pareto import maximize

engine = Okapi(
    preds_source="data/val_preds/",
    gt_path="data/val_gt.npy",
    population_size=6,
    population_multiplier=2,
    tournament_size=3,
    minimize_node_count=True,
    objective_functions=(average_precision_fitness,),
    objectives=(maximize,),
    allowed_ops=(
        MEAN,
        MIN,
        MAX,
        WEIGHTED_MEAN,
        CLOSE_THRESHOLD,
        FAR_THRESHOLD,
        LOGIT_MEAN,
        WEIGHTED_LOGIT_MEAN,
    ),
    max_depth=3,
    backend="numpy",
    seed=0,
)

engine.train(iterations=50)

pareto_trees = engine.pareto_trees
pareto_fitnesses = engine.pareto_fitnesses
best_idx = int(pareto_fitnesses[:, 0].argmax())
best_tree = pareto_trees[best_idx]

print(best_tree)
print(f"Nodes: {best_tree.nodes_count}, depth: {best_tree.depth}")
test_preds = best_tree.do_pred_on_another_tensors(preds_directory="data/test_preds/")
```

## Documentation

Build or preview the documentation locally with MkDocs:

```bash
uv run mkdocs serve
```

Then open `http://127.0.0.1:8000`. The site covers:

- **Getting Started:** installation, input layouts, multiclass normalisation, shrinkage, persistence, and visualisation.
- **Concepts:** tree representation and stateful execution, operator definitions, evolutionary loop and bloat control, and Pareto survival selection.
- **Guides & API:** NumPy and PyTorch backends, streaming memory, callbacks, and complete API reference generated from docstrings.

## Research Background and Citation

OKAPI builds on the stateful tree formulation introduced in GIRAFFE and later applied to multi-cohort clinical ECG classification. It forms the methodological core of the doctoral dissertation *Automated Deep Ensemble Design in the Wild* (Silesian University of Technology, 2026).

```bibtex
@inproceedings{kucharski2024giraffe,
  title     = {{GIRAFFE}: A Genetic Programming Algorithm to Build Deep Learning Ensembles for {ECG} Arrhythmia Classification},
  author    = {Kucharski, Damian and Wijata, Agata M. and Fu, Lu and Lin, Weidong and Xue, Yumei and Kawa, Jacek and Zheng, Yalin and Lip, Gregory Y. H. and Nalepa, Jakub},
  booktitle = {2024 IEEE International Conference on Image Processing (ICIP)},
  year      = {2024},
  pages     = {3070--3076},
  publisher = {IEEE},
  doi       = {10.1109/ICIP51287.2024.10647780}
}

@article{czerwinski2025npj,
  title   = {Interpretable Arrhythmia Detection in {ECG} Scans Using Deep Learning Ensembles: A Genetic Programming Approach},
  author  = {Czerwi{\'n}ski, Arkadiusz and Kucharski, Damian and Wijata, Agata M. and Aldosari, Hanadi and Coenen, Frans and Gupta, Dhiraj and Fu, Lu and Lin, Weidong and Xue, Yumei and Kawa, Jacek and Zheng, Yalin and Lip, Gregory Y. H. and Nalepa, Jakub},
  journal = {npj Digital Medicine},
  year    = {2025},
  volume  = {8},
  number  = {1},
  pages   = {642},
  doi     = {10.1038/s41746-025-01932-4}
}
```

## Licence

MIT Licence. See [LICENSE](LICENSE) for details.
