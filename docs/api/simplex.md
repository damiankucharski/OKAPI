# Fitting a weighted probability tree

`okapi.simplex.fit_simplex_tree` fits one nonnegative weight per supplied native input. The weights sum to one and apply equally to every class. The opt-in call returns an ordinary `Tree` built with the existing `WeightedMeanNode`. The caller can supply bound single-provider `ValueNode` objects or complete bound subtrees. Exactly zero-weight operands are removed. A single surviving operand yields its subtree directly.

```python
import numpy as np
from okapi.globals import _passthrough, use_postprocessing_function
from okapi.node import ValueNode
from okapi.simplex import fit_simplex_tree

# fit_p and new_p are [row, provider] matrices of positive-class probabilities.
roots = [ValueNode([], fit_p[:, i:i+1], i) for i in range(fit_p.shape[1])]

def negative_full_brier(probabilities, labels):
    target = np.eye(probabilities.shape[1])[labels]
    return -np.square(probabilities - target).sum(axis=1).mean()

tree, info = fit_simplex_tree(roots, fit_y, objective=negative_full_brier)
bindings = {i: new_p[:, i:i+1] for i in info["active_indices"]}
with use_postprocessing_function(_passthrough):
    positive = tree.do_pred_on_another_tensors(current_tensors=bindings)
```

For multiclass, each root supplies a normalized `[row, class]` probability array. Pass `multiclass=True` and replay with `use_postprocessing_function(scale_vector_to_sum_1)` from the native multiclass path. During fitting both binary and multiclass objectives receive full `[row, class]` NumPy probabilities and the supplied integer labels. At prediction time only provider bindings are required.

The search starts at uniform weights. Each sweep evaluates a move of fixed size towards each simplex vertex, starting every proposal from the weights at the beginning of that sweep. Step sizes are 1 once, then 1/2, 1/4, 1/8, 1/16, 1/32 and 1/64 twice each. A strict improvement in penalized score replaces the incumbent. Ties retain the incumbent or the earliest equally improving provider. The fixed total is `1 + 13*M` objective calls for two or more inputs, including uniform initialization, and one call for a single input. It is a bounded direct search.

By default the search subtracts `sqrt(M/N) * sum((w - 1/M)**2)` from the supplied objective. This scale is designed for negative full-class Brier. Other objectives can supply a different unit of gain. Passing `regularized=False` removes the penalty with identical proposal counts. The returned information records weights in original input order, active indices, lambda, raw objective, penalty, penalized score and evaluation count. This fitting procedure has no dependency on a stock GP run.
