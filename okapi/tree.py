from pathlib import Path
from typing import Any, Callable, Tuple, cast

import numpy as np
from loguru import logger

from okapi.globals import BACKEND as B
from okapi.globals import (
    DEVICE,
    _builtin_postprocessor_name,
    evaluation_context,
    normalize_backend_name,
    resolve_postprocessor,
)
from okapi.lib_types import Tensor
from okapi.node import Node, OperatorNode, ValueNode, check_if_both_types_same_node_variant
from okapi.utils import Pickle


class Tree:
    """
    Represents a computational tree structure for model ensemble composition.

    The Tree class is a central component in OKAPI, representing a hierarchical structure
    of nodes that define how different models are combined. Each tree has a ValueNode as its root,
    and may contain multiple ValueNodes and OperatorNodes arranged in a tree structure.

    ValueNodes contain tensor data (model predictions), while OperatorNodes define operations
    to combine these predictions (such as mean, min, max, weighted mean). The tree's evaluation
    produces a combined prediction by recursively applying these operations.

    Trees can be manipulated through various operations like pruning, appending, and replacing
    nodes, making them suitable for evolutionary algorithms where trees evolve over generations.

    Attributes:
        root: The root node of the tree (must be a ValueNode)
        nodes: Dictionary containing lists of all value nodes and operator nodes in the tree
        mutation_chance: Probability of mutation for this tree during evolution
    """

    def __init__(
        self,
        root: ValueNode,
        mutation_chance: float = 0.1,
        *,
        backend_name: str | None = None,
        postprocessing_fn: Callable | None = None,
    ):
        self.root = root
        logger.debug(f"Creating new tree with root: {root}")

        if isinstance(self.root, OperatorNode):
            logger.error("Cannot initialize tree with OperatorNode as root")
            raise Exception("Cannot get evaluation of tree with OpNode as root")

        self.nodes: dict[str, list] = {"value_nodes": [], "op_nodes": []}
        self.mutation_chance = mutation_chance
        self._backend_name: str | None = normalize_backend_name(backend_name) if backend_name is not None else None
        self._postprocessing_fn: Callable | None = postprocessing_fn
        self._postprocessing_name: str | None = _builtin_postprocessor_name(postprocessing_fn)
        self.update_nodes()
        if backend_name is not None or postprocessing_fn is not None:
            self._clean_evals()
        logger.trace(f"Tree initialized with {len(self.nodes['value_nodes'])} value nodes and {len(self.nodes['op_nodes'])} operator nodes")

    def set_eval_context(self, backend_name: str | None = None, postprocessing_fn: Callable | None = None) -> "Tree":
        """Bind a per-tree backend and postprocessor so later calls are isolated from globals."""
        self._backend_name = normalize_backend_name(backend_name) if backend_name is not None else None
        self._postprocessing_fn = postprocessing_fn
        self._postprocessing_name = _builtin_postprocessor_name(postprocessing_fn)
        self._clean_evals()
        return self

    def _eval_context_args(self) -> tuple[str | None, Callable | None]:
        backend_name = getattr(self, "_backend_name", None)
        pf = getattr(self, "_postprocessing_fn", None)
        if pf is None:
            pf_name = getattr(self, "_postprocessing_name", None)
            if pf_name is not None:
                pf = resolve_postprocessor(pf_name)
        return backend_name, pf

    def update_nodes(self):
        """
        Update the internal collections of nodes in the tree.

        This method traverses the tree and categorizes all nodes into value nodes and operator nodes,
        updating the internal `nodes` dictionary.
        """
        logger.debug("Updating tree node collections")
        self.nodes = {"value_nodes": [], "op_nodes": []}
        root_nodes = self.root.get_nodes()
        for node in root_nodes:
            if isinstance(node, ValueNode):
                self.nodes["value_nodes"].append(node)
            else:
                self.nodes["op_nodes"].append(node)
        logger.trace(f"Updated nodes: {len(self.nodes['value_nodes'])} value nodes, {len(self.nodes['op_nodes'])} operator nodes")

    @staticmethod
    def create_tree_from_root(
        root: ValueNode,
        mutation_chance: float = 0.1,
        *,
        backend_name: str | None = None,
        postprocessing_fn: Callable | None = None,
    ) -> "Tree":
        """Create a new tree with the given root node.

        Args:
            root: The ValueNode to use as the root of the new tree.
            mutation_chance: Probability of mutation for the new tree.
            backend_name: Optional bound backend name ('numpy' or 'torch').
            postprocessing_fn: Optional bound postprocessing callable.

        Returns:
            A new Tree instance.
        """
        logger.debug(f"Creating tree from root node with mutation chance: {mutation_chance}")
        return Tree(root, mutation_chance, backend_name=backend_name, postprocessing_fn=postprocessing_fn)

    @property
    def evaluation(self) -> Tensor:
        """
        Calculate and return the evaluation of the tree.

        The evaluation is the result of recursively applying all operations
        in the tree, starting from the root node.

        Returns:
            The tensor resulting from evaluating the tree
        """
        # WARNING: This may not make sense for cases other than binary classification (Squeezing)
        # return B.squeeze(self.root.evaluation if self.root.evaluation is not None else self.root.calculate())
        if self.root.evaluation is not None:
            return self.root.evaluation
        backend_name, pf = self._eval_context_args()
        with evaluation_context(backend_name, pf):
            return self.root.calculate()

    @property
    def nodes_count(self) -> int:
        """
        Count the total number of nodes in the tree.

        Returns:
            The sum of value nodes and operator nodes
        """
        return len(self.nodes["value_nodes"]) + len(self.nodes["op_nodes"])

    @property
    def param_count(self) -> int:
        """Total number of free continuous parameters across all operator nodes in the tree."""
        return sum(int(getattr(node, "param_count", 0)) for node in self.nodes["op_nodes"])

    @property
    def total_complexity(self) -> int:
        """Parameter-free MDL/DOF complexity: structural nodes plus continuous parameters."""
        return self.nodes_count + self.param_count

    @property
    def depth(self) -> int:
        """
        Maximum depth of the tree, measured in node levels.

        The root ValueNode is level 1; a ``value -> operator -> value`` fusion has
        depth 3. This matches the convention used by the saved-tree depth scanners
        (``experiments/scan_tree_depths.py`` / ``experiments/depth_probe.py``) so that
        in-evolution caps and post-hoc audits speak the same units.

        Returns:
            The number of levels from the root to the deepest leaf.
        """

        def _node_depth(node) -> int:
            return 1 if not node.children else 1 + max(_node_depth(child) for child in node.children)

        return _node_depth(self.root)

    def _depth_map(self) -> dict:
        """Map every node to its depth from the root (root = 1), in one traversal."""
        depth = {self.root: 1}
        stack = [self.root]
        while stack:
            node = stack.pop()
            d = depth[node]
            for child in node.children:
                depth[child] = d + 1
                stack.append(child)
        return depth

    def legal_append_targets(self, max_depth: int | None = None, max_nodes: int | None = None) -> list:
        """Nodes to which ``append_new_node_mutation`` can attach within the bloat caps.

        Appending to a ValueNode inserts an operator + value child (depth +2, nodes +2);
        appending to an OperatorNode inserts a value child (depth +1, nodes +1). A node is
        a legal target iff the resulting tree still respects both caps. With both caps
        ``None`` every node qualifies (the uncapped behaviour). This is the basis of the
        deterministic, retry-free cap enforcement: the search only ever *selects* a legal
        attachment point instead of generating an illegal one and rejecting it. A depth cap
        therefore never forbids appending outright -- it just restricts growth to shallow
        nodes, which is exactly how compact *wide* trees form at e.g. ``max_depth=3``.
        """
        n = self.nodes_count
        depth_of = self._depth_map()
        targets: list = []
        for node in self.nodes["value_nodes"]:
            if (max_nodes is None or n + 2 <= max_nodes) and (max_depth is None or depth_of[node] + 2 <= max_depth):
                targets.append(node)
        for node in self.nodes["op_nodes"]:
            if (max_nodes is None or n + 1 <= max_nodes) and (max_depth is None or depth_of[node] + 1 <= max_depth):
                targets.append(node)
        return targets

    def _clean_evals(self):
        """
        Reset the cached evaluation results for all value nodes in the tree.

        This forces recalculation of node evaluations when the tree structure changes.
        """
        logger.debug("Clearing cached evaluations for all value nodes")
        for node in self.nodes["value_nodes"]:
            node.evaluation = None

    def _clean_values_and_evals(self):
        for value_node in self.nodes["value_nodes"]:
            value_node.value = value_node.evaluation = None

    def recalculate(self) -> Tensor:
        """
        Force recalculation of the tree evaluation.

        This method clears any cached evaluations and triggers a fresh calculation.
        It also updates the nodes dictionary

        Returns:
            The newly calculated evaluation of the tree
        """
        logger.debug("Recalculating tree evaluation")
        self._clean_evals()
        self.update_nodes()
        evaluation = self.evaluation
        logger.trace("Tree recalculation complete")
        return evaluation

    def predict(self, clear_cache: bool = True) -> Tensor:
        """Compute tree evaluation and return a detached copy.

        Args:
            clear_cache: If True (default), clears all ValueNode evaluation caches
                after computing the result.

        Returns:
            Tensor resulting from evaluating the tree.
        """
        logger.debug("Computing prediction with cache management")
        backend_name, pf = self._eval_context_args()
        # Scoped eager-free: free per-node .evaluation caches as each parent op
        # consumes them. try/finally so .calculate() elsewhere keeps the "caches
        # remain after eval" behavior used by tests and debugging.
        self._clean_evals()
        prev_flag = Node._EAGER_FREE_EVALS
        Node._EAGER_FREE_EVALS = True
        try:
            with evaluation_context(backend_name, pf), B.no_grad():
                result = self.evaluation
        finally:
            Node._EAGER_FREE_EVALS = prev_flag

        if clear_cache:
            # Tree no longer holds a ref to result; caller's alias is unique.
            self._clean_evals()
            logger.trace("Evaluation caches cleared")
            return result
        # Cache kept → result is aliased by self.root.evaluation. Return a clone
        # so the caller cannot mutate internal state through it.
        with evaluation_context(backend_name, pf):
            return B.clone(result)

    def copy(self) -> "Tree":
        """Create a deep copy of the tree, preserving its evaluation context.

        Returns:
            A new Tree instance that is a deep copy of the current tree.
        """
        logger.debug("Creating deep copy of tree")
        root_copy: ValueNode = cast(ValueNode, self.root.copy_subtree())
        backend_name, pf = self._eval_context_args()
        return Tree.create_tree_from_root(
            root_copy,
            mutation_chance=self.mutation_chance,
            backend_name=backend_name,
            postprocessing_fn=pf,
        )

    def prune_at(self, node: Node) -> Node:
        """
        Remove a node and its subtree from the tree.

        This method removes the specified node and all its descendants from the tree.
        If the node is the only child of an operator node, that operator node will
        also be pruned.

        Args:
            node: The node to prune from the tree

        Returns:
            The pruned node (which is no longer part of the tree). If parent was pruned, the parent will be returned.

        Raises:
            ValueError: If the node is not found in the tree or if attempting to prune the root node
        """
        logger.debug(f"Pruning node from tree: {node}")

        if node not in self.nodes["value_nodes"] and node not in self.nodes["op_nodes"]:
            logger.error(f"Attempted to prune node not in tree: {node}")
            raise ValueError("Node not found in tree")

        if node.parent is None:
            logger.error("Cannot prune root node")
            raise ValueError("Cannot prune root node")

        if isinstance(node.parent, OperatorNode) and (
            len(node.parent.children) < 2
        ):  # if only child of op node is to be pruned, remove the parent instead
            logger.debug(f"Node is the only child of operator node, pruning parent: {node.parent}")
            return self.prune_at(node.parent)

        subtree_nodes = node.get_nodes()
        node_count = len(subtree_nodes)

        logger.debug(f"Removing {node_count} nodes in subtree")
        for subtree_node in subtree_nodes:
            if isinstance(subtree_node, ValueNode):
                self.nodes["value_nodes"].remove(subtree_node)
            else:
                self.nodes["op_nodes"].remove(subtree_node)

        node.parent.remove_child(node)
        logger.debug("Pruning complete, clearing cached evaluations")
        self._clean_evals()
        return node

    def append_after(self, node: Node, new_node: Node):
        """
        Append a new node as a child of an existing node.

        The new node must be of a different type than the existing node
        (i.e., value nodes can only append operator nodes and vice versa).

        Args:
            node: The existing node to which the new node will be appended
            new_node: The new node to append

        Raises:
            ValueError: If the node is not found in the tree or if attempting to append
                       a node of the same type
        """
        logger.debug(f"Appending node {new_node} after {node}")

        if node not in self.nodes["value_nodes"] and node not in self.nodes["op_nodes"]:
            logger.error(f"Attempted to append to node not in tree: {node}")
            raise ValueError("Node not found in tree")

        if check_if_both_types_same_node_variant(type(node), type(new_node)):
            logger.error(f"Cannot append node of same type: {type(node).__name__} and {type(new_node).__name__}")
            raise ValueError("Cannot append node of the same type")

        subtree_nodes = new_node.get_nodes()
        logger.debug(f"Adding {len(subtree_nodes)} nodes from subtree")

        for subtree_node in subtree_nodes:
            if isinstance(subtree_node, ValueNode):
                self.nodes["value_nodes"].append(subtree_node)
            else:
                self.nodes["op_nodes"].append(subtree_node)

        node.add_child(new_node)
        logger.debug("Append complete, clearing cached evaluations")
        self._clean_evals()

    def replace_at(self, at: Node, replacement: Node) -> "Tree":
        """
        Replace a node in the tree with another node.

        The replacement node must be of the same type as the node being replaced.
        This operation preserves the parent-child relationships.

        Args:
            at: The node to be replaced
            replacement: The new node that will replace the existing node

        Returns:
            Self reference to allow method chaining

        Raises:
            AssertionError: If the replacement node is not of the same type as the node being replaced
        """
        assert (isinstance(replacement, ValueNode) and isinstance(at, ValueNode)) or (
            isinstance(replacement, OperatorNode) and isinstance(at, OperatorNode)
        ), "Replacement node must be of the same parent type (ValueNode or OperatorNode) as the node being replaced"
        at_parent = at.parent

        if at_parent is None:
            assert isinstance(self.root, ValueNode), "Root must be a value node"
            assert isinstance(replacement, ValueNode), "Replacement for root must be a value node"
            logger.warning("Node at replacement is root node")
            self.root = replacement
        else:
            at_parent.replace_child(at, replacement)

        if isinstance(at, ValueNode):
            self.nodes["value_nodes"].remove(at)
            self.nodes["value_nodes"].append(replacement)
        else:
            self.nodes["op_nodes"].remove(at)
            self.nodes["op_nodes"].append(replacement)

        self._clean_evals()
        return self

    def get_random_node(self, nodes_type: str | None = None, allow_root: bool = True, allow_leaves: bool = True) -> Node:
        """
        Get a random node from the tree based on specified constraints.

        Args:
            nodes_type: Optional type of nodes to consider ('value_nodes' or 'op_nodes')
                       If None, a random type will be chosen
            allow_root: Whether to allow selecting the root node
            allow_leaves: Whether to allow selecting leaf nodes

        Returns:
            A randomly selected node that satisfies the constraints

        Raises:
            ValueError: If no node satisfying the constraints is found
        """
        if self.root.children == []:
            if allow_root:
                if nodes_type is None or nodes_type == "value_nodes":
                    return self.root
                else:
                    raise ValueError("Tree has only root node and nodes_type is not value_nodes")
            else:
                raise ValueError("Tree has only root node and allow_root is set to False")

        if nodes_type is not None:
            assert nodes_type in ("value_nodes", "op_nodes"), f'Unsupported node type "{nodes_type}" selected.'
            nodes_types = [
                nodes_type,
            ]
        else:
            nodes_types = list(np.random.permutation(["op_nodes", "value_nodes"]))

        for nodes_type in nodes_types:
            assert nodes_type is not None, "Nodes type cannot be None"
            order = np.random.permutation(len(self.nodes[nodes_type]))
            for i in order:
                node = self.nodes[nodes_type][i]
                if (allow_leaves or node.children != []) and (allow_root or node != self.root):
                    return node
        raise ValueError("No node found that complies to the constraints")

    @property
    def unique_value_node_ids(self) -> list:
        """
        Get the unique IDs of all value nodes in the tree.

        Returns:
            A list of unique IDs from all value nodes
        """
        return list(set([node.id for node in self.nodes["value_nodes"]]))

    @property
    def value_nodes(self):
        return self.nodes["value_nodes"]

    @property
    def op_nodes(self):
        return self.nodes["op_nodes"]

    def save_tree_architecture(self, output_path: str | Path) -> None:
        """Save the tree architecture (and built-in evaluation context) to a pickle file.

        Parent directories are created automatically if they do not exist. Built-in
        postprocessors (``passthrough`` and ``scale_vector_to_sum_1``) are stored by
        name so trees reload cleanly in a fresh process; custom callables can be
        supplied again via ``postprocessing_function`` in :meth:`load_tree_architecture`
        or :meth:`load_tree`.

        Args:
            output_path: Path where the tree architecture will be saved.
        """
        logger.info(f"Saving tree architecture to {output_path}")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        copy_tree = self.copy()
        copy_tree._clean_values_and_evals()
        # Built-in postprocessors reload by name; drop callable refs so custom lambdas
        # never break pickling (callers pass custom callables back at load time).
        raw_pf = getattr(copy_tree, "_postprocessing_fn", None)
        pf_name = _builtin_postprocessor_name(raw_pf)
        if pf_name is not None:
            copy_tree._postprocessing_name = pf_name
            copy_tree._postprocessing_fn = None
        else:
            if raw_pf is not None:
                logger.warning(
                    "Custom postprocessing function {!r} is not serialized; pass postprocessing_function to "
                    "Tree.load_tree_architecture() or Tree.load_tree() when reloading.",
                    raw_pf,
                )
            copy_tree._postprocessing_name = None
            copy_tree._postprocessing_fn = None

        Pickle.save(out, copy_tree)
        logger.debug("Tree architecture saved successfully")

    @staticmethod
    def load_tree_architecture(
        architecture_path: str | Path,
        *,
        postprocessing_function: Callable | None = None,
        backend: str | None = None,
    ) -> "Tree":
        """Load a tree architecture from a file and restore its evaluation context.

        Older saved trees lacking stored context attributes default to ``None``
        (using the active globals unless explicit overrides are supplied).

        Args:
            architecture_path: Path to the saved tree architecture file.
            postprocessing_function: Optional postprocessing callable override.
            backend: Optional backend name override ('numpy' or 'torch').

        Returns:
            The loaded Tree object without tensor values.
        """
        logger.info(f"Loading tree architecture from {architecture_path}")
        tree = Pickle.load(architecture_path)
        saved_backend = getattr(tree, "_backend_name", None)
        saved_pf_name = getattr(tree, "_postprocessing_name", None)
        saved_pf = getattr(tree, "_postprocessing_fn", None)
        resolved_pf = (
            postprocessing_function
            if postprocessing_function is not None
            else (saved_pf if saved_pf is not None else resolve_postprocessor(saved_pf_name))
        )
        tree.set_eval_context(backend if backend is not None else saved_backend, resolved_pf)
        logger.debug("Tree architecture loaded successfully")
        return tree

    def _load_tensors_from_path(self, preds_directory):
        current_tensors = {}
        preds_directory = Path(preds_directory)
        for value_node in self.nodes["value_nodes"]:
            node_id = value_node.id
            if node_id not in current_tensors:
                logger.debug(f"Loading tensor for node ID: {node_id}")
                current_tensors[node_id] = B.load(preds_directory / str(node_id), DEVICE)
            else:
                logger.trace(f"Using pre-loaded tensor for node ID: {node_id}")
        return current_tensors

    def _load_tensors_to_tree(self, preds_directory, current_tensors):
        if preds_directory is not None:
            preds_directory = Path(preds_directory)
            loaded_tensors = self._load_tensors_from_path(preds_directory)
            current_tensors.update(loaded_tensors)
        for value_node in self.nodes["value_nodes"]:
            node_id = value_node.id
            value_node.value = current_tensors[node_id]
        return current_tensors

    def do_pred_on_another_tensors(
        self, preds_directory: None | str | Path = None, current_tensors: None | dict = None, return_tree=False
    ) -> tuple[None | Tensor, "Tree"] | Tensor:
        assert not all([current_tensors is not None, preds_directory is not None]), (
            "Either preds directory or current tensors needs to be set, not both"
        )
        assert any([current_tensors is not None, preds_directory is not None]), (
            "Either preds directory or current tensors needs to be set, none was set"
        )

        if current_tensors is None:
            current_tensors = {}
        copy_tree = self.copy()
        copy_tree._clean_values_and_evals()
        backend_name, pf = copy_tree._eval_context_args()
        with evaluation_context(backend_name, pf):
            current_tensors = copy_tree._load_tensors_to_tree(preds_directory, current_tensors)
            out = copy_tree.predict(clear_cache=True)
        if return_tree:
            return out, copy_tree

        return out

    @staticmethod
    def load_tree(
        architecture_path: str | Path,
        preds_directory: str | Path,
        tensors: dict = {},
        *,
        postprocessing_function: Callable | None = None,
        backend: str | None = None,
    ) -> Tuple["Tree", dict]:
        """Load a complete tree with tensor values from files.

        Args:
            architecture_path: Path to the saved tree architecture file.
            preds_directory: Directory containing the tensor files.
            tensors: Optional dictionary of pre-loaded tensors.
            postprocessing_function: Optional postprocessing callable override.
            backend: Optional backend name override ('numpy' or 'torch').

        Returns:
            A tuple of ``(loaded_tree, loaded_tensors_dict)``.
        """
        logger.info(f"Loading complete tree from {architecture_path} with tensors from {preds_directory}")
        logger.debug(f"Starting with {len(tensors)} pre-loaded tensors")

        current_tensors = {}
        current_tensors.update(tensors)  # tensors argument is mutable and we do not want to modify it

        loaded = Tree.load_tree_architecture(
            architecture_path,
            postprocessing_function=postprocessing_function,
            backend=backend,
        )
        backend_name, pf = loaded._eval_context_args()
        with evaluation_context(backend_name, pf):
            current_tensors = loaded._load_tensors_to_tree(preds_directory, current_tensors)

        logger.info(
            f"Tree loaded successfully with {len(loaded.nodes['value_nodes'])} value nodes and {len(loaded.nodes['op_nodes'])} operator nodes"
        )
        return loaded, current_tensors

    def structural_key(self) -> tuple:
        """Exact immutable program identity preserving topology and full-precision parameters."""
        records = []
        pending: list[Node] = [self.root]
        while pending:
            node = pending.pop()
            records.append((type(node), len(node.children), _node_parameters(node)))
            pending.extend(reversed(node.children))
        return tuple(records)

    def __repr__(self) -> str:
        """
        Get a string representation of the tree.

        Returns:
            A string representation formed by concatenating the code of all nodes
        """
        return "_".join(node.code for node in self.root.get_nodes())


def _node_parameters(node: Node) -> tuple:
    """Return an immutable exact parameter tuple for deduplication."""
    if isinstance(node, ValueNode):
        return (node.id,)
    params: list[tuple[Any, ...]] = []
    for attr in ("_weights", "_bias", "threshold", "closest", "temperature", "shift", "w_low", "w_high", "tau", "gamma"):
        if hasattr(node, attr):
            val = getattr(node, attr)
            if isinstance(val, np.ndarray):
                params.append((attr, tuple(map(float, val.ravel())), val.shape))
            elif isinstance(val, list):
                params.append((attr, tuple(float(v) for v in val)))
            else:
                params.append((attr, val))
    return tuple(params)
