import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pytest

from okapi.backend.backend import Backend
from okapi.backend.numpy_backend import NumpyBackend
from okapi.functions import scale_vector_to_sum_1
from okapi.globals import postprocessing_function, set_postprocessing_function, use_postprocessing_function
from okapi.node import MinNode, Node, ValueNode
from okapi.tree import Tree


@pytest.fixture(autouse=True)
def reset_default(monkeypatch):
    monkeypatch.setattr(postprocessing_function, "_postprocessing_function", lambda x: x)
    monkeypatch.setattr(Backend, "_current_backend", NumpyBackend)


def test_nested_exception_and_default_updates_have_distinct_lifetimes():
    with use_postprocessing_function(lambda x: x + 1):
        assert postprocessing_function(5) == 6
        with pytest.raises(RuntimeError):
            with use_postprocessing_function(lambda x: x + 2):
                set_postprocessing_function(lambda x: x + 3)
                assert postprocessing_function(5) == 7
                raise RuntimeError("end inner scope")
        assert postprocessing_function(5) == 6
    assert postprocessing_function(5) == 8
    with pytest.raises(TypeError, match="callable"):
        with use_postprocessing_function(None):
            pass
    assert postprocessing_function(5) == 8


def test_parallel_tree_predictions_use_their_own_normalization_and_leave_default_alone():
    barrier = Barrier(3)

    def predict(scope):
        # Disjoint minimum first creates zero total mass in every class.
        tree = Tree(ValueNode([MinNode([ValueNode(None, np.array([[0.0, 1.0]]), 1)])], np.array([[1.0, 0.0]]), 0))
        with use_postprocessing_function(scope):
            barrier.wait(timeout=5)
            result = tree.predict()
            barrier.wait(timeout=5)
        return result, postprocessing_function(2)

    with ThreadPoolExecutor(2) as pool:
        normal = pool.submit(predict, scale_vector_to_sum_1)
        identity = pool.submit(predict, lambda x: x)
        barrier.wait(timeout=5)
        assert postprocessing_function(2) == 2
        barrier.wait(timeout=5)
        p, after_normal = normal.result()
        q, after_identity = identity.result()
    np.testing.assert_array_equal(p, [[0.5, 0.5]])
    np.testing.assert_array_equal(q, [[0.0, 0.0]])
    assert after_normal == after_identity == 2


def test_async_siblings_keep_separate_overrides_on_the_same_thread():
    async def observe():
        one, two = asyncio.Event(), asyncio.Event()

        async def first():
            with use_postprocessing_function(lambda x: x + 1):
                one.set()
                await two.wait()
                return postprocessing_function(0)

        async def second():
            await one.wait()
            with use_postprocessing_function(lambda x: x + 2):
                two.set()
                await asyncio.sleep(0)
                return postprocessing_function(0)

        return await asyncio.gather(first(), second())

    assert asyncio.run(observe()) == [1, 2]
    assert postprocessing_function(0) == 0


def test_normalization_keeps_numpy_float32_dtype_and_exact_nonempty_rows():
    rows = np.array([[0.05, 0.125, 0.5], [0.0, 0.0, 0.0], [0.01, 0.2, 0.38]], dtype=np.float32)
    output = scale_vector_to_sum_1(rows)
    assert output.dtype == rows.dtype
    nonempty = rows[[0, 2]]
    np.testing.assert_array_equal(output[[0, 2]], nonempty / nonempty.sum(axis=1, keepdims=True))
    np.testing.assert_array_equal(output[1], np.full(3, 1 / 3, dtype=np.float32))


def test_retained_tree_output_follows_nested_scopes_and_default_updates():
    child = ValueNode(None, np.array([[0.4, 0.6]]), "b")
    tree = Tree(ValueNode([MinNode([child])], np.array([[0.8, 0.2]]), "a"))
    np.testing.assert_array_equal(tree.predict(clear_cache=False), [[0.4, 0.2]])
    other_wrapper = Tree(tree.root)
    with use_postprocessing_function(scale_vector_to_sum_1):
        np.testing.assert_allclose(other_wrapper.predict(clear_cache=False), [[2 / 3, 1 / 3]])
    np.testing.assert_array_equal(tree.evaluation, [[0.4, 0.2]])
    set_postprocessing_function(scale_vector_to_sum_1)
    np.testing.assert_allclose(tree.predict(), [[2 / 3, 1 / 3]])


def test_overlapping_predictions_restore_eager_free_in_each_thread():
    first_entered, second_entered = Event(), Event()
    allow_first_exit, allow_second_exit = Event(), Event()

    def worker(entered, release):
        class PausedLeaf(ValueNode):
            def calculate(self):
                assert Node._eager_free_enabled()
                entered.set()
                assert release.wait(timeout=5)
                return super().calculate()

        Tree(PausedLeaf(None, np.array([[0.5]]), 0)).predict()
        return Node._eager_free_enabled()

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(worker, first_entered, allow_first_exit)
        assert first_entered.wait(timeout=5)
        second = pool.submit(worker, second_entered, allow_second_exit)
        assert second_entered.wait(timeout=5)
        try:
            assert not Node._eager_free_enabled()
            allow_first_exit.set()
            assert not first.result(timeout=5)
        finally:
            allow_first_exit.set()
            allow_second_exit.set()
        assert not second.result(timeout=5)
    assert not Node._eager_free_enabled()
