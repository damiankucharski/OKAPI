# Tree Representation and Stateful Execution

<div class="ok-meta-strip">
  <span class="ok-badge ok-badge--id">okapi.tree</span>
  <span class="ok-badge ok-badge--id">okapi.node</span>
  <span class="ok-badge">Alternating GP Trees</span>
</div>

<p class="ok-lead">OKAPI represents every ensemble as an ordered, rooted tree of strictly alternating Value Nodes and Operator Nodes executed through a mutable evaluation accumulator.</p>

## Alternating Structure and Node Types

An OKAPI fusion tree $\mathcal{T}$ is defined as

$$
\mathcal{T} = (V, O, E, \prec_{\mathrm{sib}}),
$$

where $V$ is the set of **Value Nodes**, $O$ is the set of **Operator Nodes**, $E$ is the set of parent to child edges, and $\prec_{\mathrm{sib}}$ specifies the left to right order among siblings. Every edge connects a Value Node to an Operator Node or an Operator Node to a Value Node. Every Operator Node has at least one child Value Node, and the root is always a Value Node. As a consequence, every leaf is also a Value Node.

- **Value Nodes (`ValueNode`)** store two fields for one base model:
    - `value`: the stored predictions $f_m(\mathbf{X}_{\mathcal{V}}) \in \mathbb{R}^{N_{\mathcal{V}} \times D_{\mathrm{out}}}$. This tensor remains fixed during evaluation and is repointed to new prediction files when the tree is evaluated on another split via `do_pred_on_another_tensors`.
    - `evaluation`: a dynamic accumulator initialised from `value`. Child Operator Nodes overwrite this field as their outputs propagate upward. The root node's `evaluation` holds the final ensemble prediction.
- **Operator Nodes (`OperatorNode`)** gather the `evaluation` fields of their parent Value Node and all child Value Nodes, apply a reduction along the input axis, and return the result to replace the parent Value Node's `evaluation` field.

The minimal valid tree contains a single Value Node with no children and emits the unmodified predictions of one base model. Strict alternation plays a role analogous to strong typing in genetic programming: crossover and mutation match node types so every generated tree remains syntactically valid.

<figure class="ok-figure ok-figure--medium" markdown="span">
  ![Minimal OKAPI tree compared with a three-model Mean ensemble](../assets/figures/tree-structure.svg)
  <figcaption markdown="span"><strong>Tree structure examples.</strong> <strong>(a)</strong> The simplest tree consists of a single Value Node representing one base model. <strong>(b)</strong> A tree with three Value Nodes and one Operator Node (Mean) combining them. Blue and orange rounded rectangles denote Value Nodes and Operator Nodes, respectively.</figcaption>
</figure>

## Constructive Initialisation and Growth

Standard genetic programming typically initialises populations with ramped half-and-half trees of varying depth. Adding a second model to a single terminal requires replacing the root with a new operator and pushing the original terminal down one level. Repeating this operation moves the original model progressively deeper.

OKAPI starts from depth-one trees containing one Value Node each. When structural mutation appends a new model below a Value Node, it inserts an Operator Node and the new Value Node as descendants while keeping the existing Value Node as the accumulator.

<figure class="ok-figure ok-figure--medium" markdown="span">
  ![Comparison between OKAPI in-place growth and standard GP push-down growth](../assets/figures/constructive-growth.svg)
  <figcaption markdown="span"><strong>Constructive initialisation and growth.</strong> <strong>(a)</strong> OKAPI appends an Operator and Value branch below an existing Value Node, keeping the base prediction as the root accumulator. <strong>(b)</strong> Standard GP replaces the root with an operator and pushes the original prediction down one level.</figcaption>
</figure>

## Stateful Execution

Standard GP trees usually encode pure functions whose output is independent of sibling order. In OKAPI, execution order is part of the program semantics because sibling Operator Nodes read and overwrite their shared parent's `evaluation` field sequentially from left to right.

Evaluation starts at the root and recurses downward to the leaves:

1. For a **Value Node** $v$: set `v.evaluation = v.value`. For each child Operator Node $o$ in left to right order, evaluate $o$ and assign its return value to `v.evaluation`. Return `v.evaluation`.
2. For an **Operator Node** $o$: read `parent.evaluation` as the first input slice. Evaluate every child Value Node $v_1, \ldots, v_k$ in left to right order and collect their `evaluation` fields as the remaining input slices. Apply the operator reduction across the input axis, apply the configured postprocessing function, and return the resulting tensor.

Calling `tree.predict(clear_cache=True)` resets cached evaluations, executes this traversal inside `no_grad`, frees intermediate Value Node caches as soon as their parent operator consumes them, and returns a detached copy of the root output.

<figure class="ok-figure" markdown="span">
  ![Step-by-step execution trace of the Evaluation field in an OKAPI tree](../assets/figures/stateful-execution.svg)
  <figcaption markdown="span"><strong>Stateful execution trace.</strong> Operator Nodes execute in numbered order (1 Max, 2 Min, 3 Mean). Step 2 (Min) reads the updated <code>E</code> field of $V_2$ produced by Step 1 (Max), and Step 3 (Mean) combines $V_1$ with the final accumulated state of $V_2$.</figcaption>
</figure>

## Sequential Refinement Interpretation

Because every Value Node maintains both its original prediction and its accumulated `evaluation`, every subtree rooted at a Value Node is a valid ensemble on its own. Sibling branches attached to a Value Node execute from left to right, so each branch refines the prediction produced by the branches to its left. This structure resembles stagewise refinement, discovered by evolutionary search over frozen base models rather than by greedy fitting of residual targets.

<figure class="ok-figure ok-figure--medium" markdown="span">
  ![Sequential refinement view of sibling branches in an OKAPI tree](../assets/figures/residual-correction.svg)
  <figcaption markdown="span"><strong>Sequential refinement view of an OKAPI tree.</strong> The root Value Node supplies the initial prediction, and attached branches sequentially refine its <code>evaluation</code> field. The same interpretation applies recursively to Value Nodes deeper in the tree.</figcaption>
</figure>

## Effect of Alternating Structure on Pruning and Crossover

In standard GP with variable arity, deleting a branch can leave an operator with a single remaining input, producing redundant dead code. In OKAPI, removing a Value Node that is the sole child of an Operator Node also removes that connecting Operator Node recursively, so unary dead operators cannot remain.

Sequential modifications also stay flat rather than forming deeply skewed chains of nested operators. Sibling branches remain attached to the same Value Node, so modifying one branch leaves the topology of neighbouring branches intact (although later siblings still read the updated accumulator). Finally, subtree crossover exchanges only nodes of matching type: swapping Value subtrees replaces a baseline together with its refinements, whereas swapping Operator subtrees replaces the combination rule applied to an existing baseline.
