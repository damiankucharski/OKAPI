"""Label-free proposals made of one native MIN or MAX and two raw providers."""

from collections.abc import Sequence
from itertools import combinations
from numbers import Integral

import numpy as np

from okapi.node import MaxNode, MinNode, ValueNode
from okapi.tree import Tree

PairProposal = tuple[str, int, int]
_NODE_TYPES = {"min": MinNode, "max": MaxNode}


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def pair_schedule(n_providers: int, k: int, *, seed, policy: str, operators: Sequence[str] = ("min", "max")) -> tuple[PairProposal, ...]:
    """Draw exactly k typed, unordered, distinct-provider proposals.

    Catalog order is lexicographic provider pair (i, j), i < j, then supplied
    operator order within that pair. "iid" draws uniformly with replacement.
    "unique" shuffles the catalog, consumes one full permutation, then shuffles
    again as needed. Repeats across permutation boundaries are allowed.
    A larger k extends the initial sequence for fixed inputs and seed.

    For an operator-balanced suffix, request a separate schedule per operator
    with independently seeded streams and interleave them in fixed order. Keep
    the same operator-specific seed across competing policies. Every proposal,
    including a repeat, must receive its own fit score for matched call budgets.
    """
    if not _integer(n_providers) or n_providers < 2:
        raise ValueError("n_providers must be an integer >= 2")
    if not _integer(k) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if policy not in ("iid", "unique"):
        raise ValueError("policy must be 'iid' or 'unique'")
    if isinstance(operators, str):
        operators = (operators,)
    if not isinstance(operators, Sequence) or not operators or any(op not in ("min", "max") for op in operators):
        raise ValueError("operators must be a nonempty ordered sequence of 'min' or 'max'")
    if len(set(operators)) != len(operators):
        raise ValueError("operators must not contain duplicates")
    if seed is None or isinstance(seed, (np.random.Generator, np.random.BitGenerator, bool, np.bool_)):
        raise ValueError("Supply a reproducible seed, such as a nonnegative integer or a SeedSequence")
    rng = np.random.default_rng(seed)
    if not k:
        return ()

    pairs = tuple(combinations(range(n_providers), 2))
    space = len(pairs) * len(operators)
    if policy == "iid":
        draws = rng.integers(space, size=k)
    else:
        # Consume complete shuffled catalogs even if a run ends partway through
        # a cycle, preserving prefixes across different requested budgets.
        cycles = [rng.permutation(space) for _ in range((k + space - 1) // space)]
        draws = np.concatenate(cycles)[:k]
    return tuple((operators[slot % len(operators)], *pairs[slot // len(operators)]) for slot in draws)


def pair_tree(roots: Sequence[ValueNode], proposal: PairProposal) -> Tree:
    """Build one ordinary three-node native tree in the public provider order.

    Each operand is a raw ValueNode. Slot i becomes the parent and j the
    operator's child. New nodes share their source tensors but own their tree
    links and caches. Two unbound leaves can be used to produce an architecture
    for subsequent rebinding through Tree.do_pred_on_another_tensors.

    Binary bindings are positive-class probabilities shaped (N, 1); use the
    identity postprocessor. For multiclass, bind (N, C) with C >= 3 and use
    scale_vector_to_sum_1 for coordinatewise MIN/MAX followed by normalization.
    """
    operator, i, j = proposal
    if operator not in _NODE_TYPES or not (_integer(i) and _integer(j) and 0 <= i < j < len(roots)):
        raise ValueError("A proposal must use ('min' or 'max', i, j) with 0 <= i < j < provider count")
    left, right = roots[i], roots[j]
    if not all(isinstance(raw, ValueNode) and not raw.children for raw in (left, right)) or left.id == right.id:
        raise ValueError("The two operands must be distinct raw provider ValueNodes")
    if (left.value is None) != (right.value is None):
        raise ValueError("Both operands must be bound, or both must be unbound")
    if left.value is not None:
        shape = tuple(left.value.shape)
        if shape != tuple(right.value.shape) or len(shape) != 2 or not shape[0] or shape[1] < 1 or shape[1] == 2:
            raise ValueError("Bind matching (N, 1) positive-class binary or (N, C) multiclass scores with C >= 3")
    root = ValueNode([_NODE_TYPES[operator]([ValueNode(None, right.value, right.id)])], left.value, left.id)
    return Tree(root)
