from typing import Callable, Sequence, Type

import numpy as np
from loguru import logger

from okapi.lib_types import Tensor
from okapi.node import MeanNode, OperatorNode, ValueNode
from okapi.tree import Tree


def mutate_parameters(tree: Tree, mutation_strength: float = 0.1, **kwargs: object) -> Tree:
    """
    Mutate parameters of all parametrized nodes in the tree.

    Iterates over all operator nodes and calls mutate_params() on each.
    When a tree is selected for parameter mutation, ALL parametrized nodes
    are mutated (deterministic once selected). The only stochasticity is
    the Gaussian noise applied within each node's mutate_params().

    Args:
        tree: The tree to mutate (modified in place after copy)
        mutation_strength: Controls magnitude of parameter changes (passed to mutate_params)
        **kwargs: Additional keyword arguments (ignored)

    Returns:
        A new Tree with mutated parameters
    """
    logger.debug(f"Applying parameter mutation with strength={mutation_strength}")
    tree = tree.copy()

    op_nodes = tree.nodes.get("op_nodes", [])
    mutated_count = 0

    for node in op_nodes:
        if node.mutate_params(mutation_strength):
            mutated_count += 1

    logger.info(f"Parameter mutation complete: {mutated_count}/{len(op_nodes)} parametrized nodes mutated")
    return tree


def append_new_node_mutation(
    tree: Tree,
    models: Sequence[Tensor],
    ids: None | Sequence[str | int] = None,
    allowed_ops: tuple[Type[OperatorNode], ...] = (MeanNode,),
    max_depth: int | None = None,
    max_nodes: int | None = None,
    **kwargs: object,
) -> Tree:
    """
    Mutation that adds a new node to the tree.

    This mutation randomly selects an existing node in the tree and appends a new node as its
    child. If the selected node is a ValueNode, a new OperatorNode is created as an intermediary,
    and the new ValueNode is added as its child. If the selected node is an OperatorNode,
    a new ValueNode is directly appended to it.

    Args:
        tree: The tree to mutate
        models: Sequence of tensor models that can be used as values for the new ValueNode
        ids: Optional sequence of identifiers for the models. If None, indices will be used
        allowed_ops: Tuple of OperatorNode types that can be used when creating a new operator node
        max_depth: Optional hard depth cap. When set (with max_nodes), the attachment point is
            drawn only from ``tree.legal_append_targets`` so the result never exceeds the caps -
            deterministic legal selection rather than generate-and-reject. ``None`` (uncapped)
            keeps the historical uniform ``get_random_node`` draw exactly.
        max_nodes: Optional hard node-count cap (see max_depth).
        **kwargs: Additional keyword arguments (ignored)

    Returns:
        A new Tree with the mutation applied (or, only under a cap that forbids every
        attachment point, the unchanged copy).
    """
    logger.debug("Applying append_new_node_mutation")
    tree = tree.copy()

    if ids is None:
        ids = list(range(len(models)))
        logger.trace("Using indices as IDs for models")
    else:
        assert len(models) == len(ids)
        logger.trace(f"Using provided IDs, confirmed length match: {len(ids)}")

    idx_model = np.random.randint(len(ids))
    logger.debug(f"Selected model ID: {ids[idx_model]}")
    if max_depth is None and max_nodes is None:
        node = tree.get_random_node()  # uncapped: historical uniform draw, unchanged
    else:
        targets = tree.legal_append_targets(max_depth=max_depth, max_nodes=max_nodes)
        if not targets:
            logger.trace("No cap-legal append target available; returning tree unchanged")
            return tree
        node = targets[np.random.randint(len(targets))]
    logger.debug(f"Selected node for mutation: {node}")

    val_node: ValueNode = ValueNode([], models[idx_model], ids[idx_model])
    logger.trace(f"Created new value node with ID: {ids[idx_model]}")

    if isinstance(node, ValueNode):
        random_op: Type[OperatorNode] = np.random.choice(np.asarray(allowed_ops))
        logger.debug(f"Selected random operator type: {random_op.__name__}")
        op_node: OperatorNode = random_op.create_node([val_node])
        logger.debug("Appending operator node with value node child after selected node")
        tree.append_after(node, op_node)
    else:
        logger.debug("Appending value node directly to operator node")
        tree.append_after(node, val_node)

    logger.info(f"Append node mutation complete, new tree has {tree.nodes_count} nodes")
    return tree


def lose_branch_mutation(tree: Tree, **kwargs: object) -> Tree:
    """
    Mutation that removes a branch from the tree.

    This mutation randomly selects a non-root, non-leaf node in the tree and removes it along
    with all its descendants, effectively pruning that branch from the tree.

    Args:
        tree: The tree to mutate
        **kwargs: Additional keyword arguments (ignored)

    Returns:
        A new Tree with the mutation applied

    Raises:
        AssertionError: If the tree has fewer than 3 nodes
    """
    logger.debug("Applying lose_branch_mutation")
    tree = tree.copy()

    if tree.nodes_count < 3:
        logger.error(f"Cannot apply lose_branch_mutation - tree is too small: {tree.nodes_count} nodes")
        assert tree.nodes_count >= 3, "Tree is too small"

    node = tree.get_random_node(allow_leaves=False, allow_root=False)
    logger.debug(f"Selected node for pruning: {node}")

    pruned = tree.prune_at(node)
    logger.info(f"Pruned branch with {len(pruned.get_nodes())} nodes, tree now has {tree.nodes_count} nodes")

    return tree


def new_tree_from_branch_mutation(tree: Tree, **kwargs: object) -> Tree:
    """
    Mutation that creates a new tree from a branch of the existing tree.

    This mutation randomly selects a non-root ValueNode, removes it from the tree along with
    its descendants, and creates a new tree with the removed node as its root.

    Args:
        tree: The tree to mutate
        **kwargs: Additional keyword arguments (ignored)

    Returns:
        A new Tree created from the selected branch

    Raises:
        AssertionError: If the tree has only one ValueNode
    """
    assert len(tree.nodes["value_nodes"]) > 1, "Tree must have more than one value node"

    logger.debug("Applying new_tree_from_branch_mutation")
    tree = tree.copy()

    node = tree.get_random_node(nodes_type="value_nodes", allow_leaves=True, allow_root=False)
    logger.debug(f"Selected value node for creating new tree: {node}")

    _ = tree.prune_at(node)  # this may return parent op node, so we still want to use the original node.
    logger.debug("Pruned node and its subtree to create new tree")

    assert isinstance(node, ValueNode)
    backend_name, pf = tree._eval_context_args()
    new_tree = Tree.create_tree_from_root(
        node,
        mutation_chance=tree.mutation_chance,
        backend_name=backend_name,
        postprocessing_fn=pf,
    )

    logger.info(f"Created new tree from branch with {new_tree.nodes_count} nodes")
    return new_tree


def get_allowed_mutations(tree: Tree, max_depth: int | None = None, max_nodes: int | None = None) -> list[Callable]:
    """
    Determines which mutation operations are valid for a given tree.

    This function checks the tree's structure and size to determine which mutations
    can be safely applied without violating constraints.

    Args:
        tree: The tree to analyze.
        max_depth: Optional hard cap on tree depth.
        max_nodes: Optional hard cap on node count.

    Note:
        Both caps are honoured *exactly* via ``tree.legal_append_targets``:
        ``append_new_node_mutation`` is offered iff at least one attachment point keeps the
        result within both caps. A depth cap does not forbid append outright -- append can
        still grow a tree *wider* by attaching to a shallow node (which is how compact
        wide trees form at e.g. ``max_depth=3``); it is excluded only when *every* point
        would overflow. The two shrinking mutations are always depth/size-safe.

    Returns:
        A list of mutation functions that are valid for the given tree.
    """
    logger.debug(f"Determining allowed mutations for tree with {tree.nodes_count} nodes")
    allowed_mutations: list[Callable] = []
    if tree.legal_append_targets(max_depth=max_depth, max_nodes=max_nodes):
        allowed_mutations.append(append_new_node_mutation)

    if tree.nodes_count >= 3:
        logger.trace("Tree is large enough for lose_branch_mutation")
        allowed_mutations.append(lose_branch_mutation)
    if len(tree.nodes["value_nodes"]) > 1:
        logger.trace("Tree has enough value nodes for new_tree_from_branch_mutation")
        allowed_mutations.append(new_tree_from_branch_mutation)

    logger.debug(f"Found {len(allowed_mutations)} allowed mutation types")
    return allowed_mutations
