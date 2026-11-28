from itertools import combinations

import numpy as np
import pytest

from okapi.backend.backend import Backend
from okapi.functions import scale_vector_to_sum_1
from okapi.globals import _passthrough, use_postprocessing_function
from okapi.node import MaxNode, MinNode, ValueNode
from okapi.pair_coverage import pair_schedule, pair_tree


@pytest.mark.parametrize("policy", ["iid", "unique"])
@pytest.mark.parametrize("ops", [("min",), ("max",), ("max", "min")])
def test_draws_match_registered_uniform_rank_schedule_with_exact_prefixes(policy, ops):
    seed, n, k = 8301, 4, 32
    menu = [(op, i, j) for i, j in combinations(range(n), 2) for op in ops]
    rng = np.random.default_rng(seed)
    if policy == "iid":
        ranks = rng.choice(len(menu), k, replace=True)
    else:
        ranks = []
        while len(ranks) < k:
            cycle = list(range(len(menu)))
            rng.shuffle(cycle)
            ranks.extend(cycle)
    expected = tuple(menu[r] for r in ranks[:k])
    got = pair_schedule(n, k, seed=seed, policy=policy, operators=ops)
    assert got == expected
    for shorter in (0, 1, 4, len(menu), len(menu) + 1):
        assert pair_schedule(n, shorter, seed=seed, policy=policy, operators=ops) == expected[:shorter]
    if policy == "unique":
        assert set(got[: len(menu)]) == set(menu)
        assert set(got[len(menu) : 2 * len(menu)]) == set(menu)
    assert pair_schedule(n, k, seed=seed + 1, policy=policy, operators=ops) != got


@pytest.mark.parametrize("policy", ["iid", "unique"])
def test_operator_strata_prefixes_and_singleton_pair_cycles(policy):
    for op_index, op in enumerate(("min", "max")):
        stream = np.random.SeedSequence([1963, op_index])
        four = pair_schedule(3, 4, seed=stream, policy=policy, operators=(op,))
        eight = pair_schedule(3, 8, seed=stream, policy=policy, operators=(op,))
        assert four == eight[:4]
        assert len(four) == 4 and all(tag == op and i < j for tag, i, j in four)
        assert pair_schedule(2, 8, seed=stream, policy=policy, operators=(op,)) == ((op, 0, 1),) * 8


@pytest.fixture(params=["numpy", "torch"])
def backend(request, monkeypatch):
    if request.param == "torch":
        pytest.importorskip("torch")
    monkeypatch.setattr(Backend, "_current_backend", Backend.get_backend())
    Backend.set_backend(request.param)
    return Backend.get_backend()


@pytest.mark.parametrize("op,kind,reduction", [("min", MinNode, np.minimum), ("max", MaxNode, np.maximum)])
def test_native_positive_binary_direction_over_every_dyadic_pair_and_rebinding(backend, op, kind, reduction):
    a, b = (np.indices((63, 63)).reshape(2, -1, 1) + 1) / 64
    x = [ValueNode(None, backend.tensor(v), k) for k, v in enumerate((a, b))]
    x[0].evaluation = backend.tensor(1 - a)
    candidate = pair_tree(x, (op, 0, 1))
    assert isinstance(candidate.root.children[0], kind) and candidate.nodes_count == 3
    assert x[0].children == [] and x[1].parent is None
    with use_postprocessing_function(_passthrough):
        p = backend.to_numpy(candidate.predict())
        np.testing.assert_array_equal(p, reduction(a, b))
        rows = [7, 2, 3001, 622]
        fresh = {k: backend.tensor(v[rows]) for k, v in enumerate((a, b))}
        np.testing.assert_array_equal(backend.to_numpy(candidate.do_pred_on_another_tensors(current_tensors=fresh)), p[rows])
    np.testing.assert_array_equal(backend.to_numpy(x[0].evaluation), 1 - a)


@pytest.mark.parametrize(
    "op,expected",
    [
        ("min", [[1 / 3, 1 / 3, 1 / 3], [1 / 4, 1 / 2, 1 / 4]]),
        ("max", [[0.5, 0.5, 0.0], [5 / 16, 4 / 16, 7 / 16]]),
    ],
)
def test_multiclass_normalized_extrema_and_unbound_tree(backend, op, expected):
    a = backend.tensor(np.array([[1.0, 0.0, 0.0], [0.5, 0.4, 0.1]]))
    b = backend.tensor(np.array([[0.0, 1.0, 0.0], [0.1, 0.2, 0.7]]))
    roots = [ValueNode(None, a, "left"), ValueNode(None, b, "right")]
    bound = pair_tree(roots, (op, 0, 1))
    unbound = pair_tree([ValueNode(None, None, root.id) for root in roots], (op, 0, 1))
    assert bound.structural_key() == unbound.structural_key()
    with use_postprocessing_function(scale_vector_to_sum_1):
        for p in (bound.predict(), unbound.do_pred_on_another_tensors(current_tensors={"left": a, "right": b})):
            np.testing.assert_allclose(backend.to_numpy(p), expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    "n,k,seed,policy,ops",
    [
        (1, 1, 0, "iid", ["min"]),
        (2, -1, 0, "iid", ["min"]),
        (True, 1, 0, "iid", ["min"]),
        (2, True, 0, "unique", ["max"]),
        (2, 1, None, "iid", ["min"]),
        (2, 1, 1, "other", ["min"]),
        (2, 1, 1, "iid", []),
        (3, 2, 1, "iid", ["min", "min"]),
        (3, 2, 1, "iid", ["sum"]),
    ],
)
def test_invalid_schedule(n, k, seed, policy, ops):
    with pytest.raises(ValueError):
        pair_schedule(n, k, seed=seed, policy=policy, operators=ops)


def test_rejects_noncanonical_pairs_duplicate_ids_and_ambiguous_binary_shapes():
    leaves = [ValueNode(None, np.ones((2, 1)), i) for i in range(2)]
    for proposal in (("min", 1, 0), ("max", 0, 0), ("xyz", 0, 1), ("min", 0, 2)):
        with pytest.raises(ValueError):
            pair_tree(leaves, proposal)
    with pytest.raises(ValueError, match="distinct raw"):
        pair_tree([leaves[0], leaves[0]], ("min", 0, 1))
    for leaf in leaves:
        leaf.value = np.full((2, 2), 0.5)
    with pytest.raises(ValueError, match="positive-class binary"):
        pair_tree(leaves, ("min", 0, 1))
