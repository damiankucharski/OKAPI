from typing import List, cast

import numpy as np
import pytest

from okapi.node import ValueNode
from okapi.pareto import maximize
from okapi.population import choose_pareto, choose_pareto_then_proximity
from okapi.tree import Tree


# Helper function to create trees for testing
def create_mock_tree(id_value):
    """Create a tree with specified ID for testing"""
    # Create a simple root node with a tensor value
    root = ValueNode(children=None, value=np.array([0.5]), id=id_value)

    # Create a regular Tree instance
    tree = Tree(root)

    return tree


class TestSelectionFunctions:
    @pytest.fixture(autouse=True)
    def setup_method(self, monkeypatch):
        """Set up test data before each test method execution"""
        # Define the mock node counts for each tree ID
        self.mock_node_counts = {
            "tree1": 10,  # Medium complexity
            "tree2": 5,  # Low complexity
            "tree3": 15,  # High complexity
            "tree4": 8,  # Medium complexity
            "tree5": 3,  # Low complexity
        }

        # Create a dictionary to store the original nodes_count method
        original_nodes_count = Tree.nodes_count

        # Create a mock nodes_count method that returns the mock value based on tree ID
        def mock_nodes_count(tree_instance):
            tree_id = str(tree_instance.root.id)
            if tree_id in self.mock_node_counts:
                return self.mock_node_counts[tree_id]
            # Fall back to the original implementation if the tree ID is not mocked
            return original_nodes_count.__get__(tree_instance)

        # Patch the nodes_count property at the class level
        monkeypatch.setattr(Tree, "nodes_count", property(mock_nodes_count))

        # Create sample trees with different IDs
        self.trees = [
            create_mock_tree("tree1"),  # Good fitness, medium complexity
            create_mock_tree("tree2"),  # Good fitness, low complexity
            create_mock_tree("tree3"),  # Medium fitness, high complexity
            create_mock_tree("tree4"),  # Low fitness, medium complexity
            create_mock_tree("tree5"),  # Medium fitness, low complexity
        ]

        # Define fitness values for each tree
        self.fitnesses = np.array([0.9, 0.85, 0.7, 0.5, 0.65]).reshape(-1, 1)
        self.objectives = [maximize]

    def test_choose_pareto(self):
        """Test that choose_pareto selects trees based on Pareto optimality"""
        # Test selecting up to 3 trees based on Pareto front
        selected_trees, selected_fitnesses = choose_pareto(cast(List[Tree], self.trees), self.fitnesses, 3, self.objectives)

        # In our test case, the Pareto-optimal trees should be:
        # - tree2: High fitness (0.85), low nodes (5)
        # - tree1: Highest fitness (0.9), medium nodes (10)
        # - tree5: Medium fitness (0.65), lowest nodes (3)

        # Check correct trees were selected
        selected_ids = [tree.root.id for tree in selected_trees]
        assert "tree1" in selected_ids
        assert "tree2" in selected_ids
        assert "tree5" in selected_ids

        # Verify fitness values match the selected trees
        for tree, fitness in zip(selected_trees, selected_fitnesses, strict=True):
            expected_fitness = self.fitnesses[self.trees.index(tree)]
            assert np.array_equal(fitness, expected_fitness), "fitnesses do not match"

        # Test with smaller selection limit than Pareto front size
        selected_trees, selected_fitnesses = choose_pareto(cast(List[Tree], self.trees), self.fitnesses, 2, self.objectives)

        # Should select the 2 best by fitness from the Pareto front
        assert len(selected_trees) == 2
        selected_ids = [tree.root.id for tree in selected_trees]
        assert "tree1" in selected_ids  # Highest fitness
        assert (
            "tree2" in selected_ids
        )  # Second highest fitness, because more pareto trees than to select. Therefore proximity based limit is triggered.

    def test_choose_pareto_then_proximity(self):
        """Test choose_pareto_then_proximity selects Pareto-optimal trees first, then fills with best remaining"""
        # Test selecting 4 trees (3 Pareto + 1 from remaining)
        selected_trees, selected_fitnesses = choose_pareto_then_proximity(cast(List[Tree], self.trees), self.fitnesses, self.objectives, 4, True)

        # First check we got the right number of trees
        assert len(selected_trees) == 4
        assert len(selected_fitnesses) == 4

        # Check all Pareto-optimal trees are included
        selected_ids = [tree.root.id for tree in selected_trees]
        assert "tree1" in selected_ids
        assert "tree2" in selected_ids
        assert "tree5" in selected_ids

        # The fourth tree should be the best remaining by fitness (tree3)
        assert "tree3" in selected_ids

        # Test with limit smaller than Pareto front
        selected_trees, selected_fitnesses = choose_pareto_then_proximity(cast(List[Tree], self.trees), self.fitnesses, self.objectives, 2, True)

        # Should select the 2 best by fitness from the Pareto front
        assert len(selected_trees) == 2
        selected_ids = [tree.root.id for tree in selected_trees]
        assert "tree1" in selected_ids  # Highest fitness
        assert "tree2" in selected_ids  # Second highest fitness

        # Test with limit larger than available trees
        selected_trees, selected_fitnesses = choose_pareto_then_proximity(cast(List[Tree], self.trees), self.fitnesses, self.objectives, 10, True)

        # Should include all trees
        assert len(selected_trees) == 5
        assert len(selected_fitnesses) == 5


def test_operator_param_count_and_dof_pareto_preserve_simpler_head():
    from okapi.functions import scale_vector_to_sum_1
    from okapi.globals import set_backend, set_postprocessing_function
    from okapi.node import (
        ClassWeightedLogitNode,
        CloseThresholdNode,
        LogitMeanNode,
        MeanNode,
        SpreadDampenedMeanNode,
        WeightedLogitMeanNode,
        WeightedMeanNode,
    )

    set_backend("numpy")
    set_postprocessing_function(scale_vector_to_sum_1)
    rng = np.random.default_rng(7)
    n, k, c = 60, 4, 5
    preds = [rng.dirichlet(np.ones(c), size=n) for _ in range(k)]

    def _make(op):
        r = ValueNode(None, preds[0], "m0")
        r.add_child(op)
        return Tree.create_tree_from_root(r)

    def _kids():
        return [ValueNode(None, preds[i], f"m{i}") for i in range(1, k)]

    t_mean = _make(MeanNode(_kids()))
    t_th = _make(CloseThresholdNode(_kids(), 0.5))
    t_lmn = _make(LogitMeanNode(_kids(), 1.0, 0.0))
    t_sdm = _make(SpreadDampenedMeanNode(_kids()))
    t_wmn = _make(WeightedMeanNode(_kids(), [0.25] * k))
    t_wlmn = _make(WeightedLogitMeanNode(_kids(), [1.0] * k, bias=0.0))
    t_cwlm = _make(ClassWeightedLogitNode(_kids(), np.ones((k, c))))

    assert t_mean.param_count == 0 and t_mean.total_complexity == k + 1
    assert t_th.param_count == 1
    assert t_lmn.param_count == 2
    assert t_sdm.param_count == 4
    assert t_wmn.param_count == k - 1
    assert t_wlmn.param_count == k + 1
    assert t_cwlm.param_count == k * c
    # All share identical structural nodes_count (k + 1)
    assert t_wlmn.nodes_count == t_cwlm.nodes_count == k + 1

    # Under nodes-only Pareto, a slightly higher-fitness 20-param head drops the 5-param head.
    fits = np.array([[0.80], [0.81]])
    p_nodes, _ = choose_pareto([t_wlmn, t_cwlm], fits, 2, (maximize,), True, complexity_mode="nodes")
    assert len(p_nodes) == 1 and p_nodes[0] is t_cwlm

    # Under DOF-aware Pareto, both heads coexist on the Pareto front.
    p_dof, _ = choose_pareto([t_wlmn, t_cwlm], fits, 2, (maximize,), True, complexity_mode="dof")
    assert len(p_dof) == 2 and t_wlmn in p_dof and t_cwlm in p_dof


def test_choose_pareto_then_proximity_handles_small_all_pareto_population():
    from okapi.node import WeightedMeanNode

    # All candidates are Pareto-optimal (complexity vs fitness trade-off), with len(trees) < n.
    t1 = Tree.create_tree_from_root(ValueNode(None, np.array([[0.2], [0.8]]), "m0"))
    r2 = ValueNode(None, np.array([[0.2], [0.8]]), "m0")
    r2.add_child(WeightedMeanNode([ValueNode(None, np.array([[0.4], [0.6]]), "m1")], weights=[0.5, 0.5]))
    t2 = Tree.create_tree_from_root(r2)
    fits = np.array([[0.8], [0.95]], dtype=np.float64)
    sel_t, sel_f = choose_pareto_then_proximity([t1, t2], fits, (maximize,), n=10, minimize_node_count=True)
    assert len(sel_t) == 2
    assert sel_f.shape == (2, 1)
