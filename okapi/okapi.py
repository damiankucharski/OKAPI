import os
from pathlib import Path
from typing import Any, Callable, Iterable, List, Sequence, Type, Union

import numpy as np
import numpy.typing as npt
import tqdm
from loguru import logger

import okapi.lib_types as lib_types
from okapi.callback import Callback
from okapi.crossover import crossover, tournament_selection_indexes
from okapi.fitness import average_precision_fitness
from okapi.globals import (
    _INHERIT_GLOBAL,
    DEVICE,
    _passthrough,
    current_backend_name,
    evaluation_context,
    normalize_backend_name,
)
from okapi.globals import BACKEND as B
from okapi.globals import (
    postprocessing_function as _global_postprocessor,
)
from okapi.lib_types import Tensor
from okapi.mutation import get_allowed_mutations, mutate_parameters
from okapi.node import OperatorNode
from okapi.operators import CLOSE_THRESHOLD, FAR_THRESHOLD, MAX, MEAN, MIN, WEIGHTED_MEAN
from okapi.pareto import _get_optimal_point_based_on_list_of_objective_functions, maximize
from okapi.population import choose_pareto, choose_pareto_then_proximity, initialize_individuals
from okapi.tree import Tree
from okapi.utils import mark_paths


class Okapi:
    """
    Main class for evolutionary model ensemble optimization.

    Okapi uses genetic programming to evolve tree-based ensembles of machine learning models.
    The algorithm creates a population of trees where each tree represents a different way of
    combining model predictions. Through evolution (crossover and mutation), it searches for
    optimal ensemble structures that maximize a fitness function.

    Each tree has ValueNodes that contain tensor predictions from individual models, and
    OperatorNodes that define how to combine these predictions (e.g., mean, min, max, weighted mean).
    The evolution process selects and combines high-performing trees to produce better ensembles.

    Attributes:
        population_size: Number of individuals in the population
        population_multiplier: Factor determining how many additional trees to generate in each iteration
        tournament_size: Number of trees to consider in tournament selection
        fitness_function: Function used to evaluate the fitness of each tree
        callbacks: Collection of callbacks for monitoring/modifying the evolution process
        allowed_ops: Operator node types allowed in tree construction
        train_tensors: Dictionary mapping model names to their prediction tensors
        gt_tensor: Ground truth tensor for comparison
        population: Current population of trees
        additional_population: Additional trees generated during evolution
    """

    def __init__(
        self,
        preds_source: Union[Path, str, Iterable[Path], Iterable[str]],
        gt_path: Union[Path, str, Iterable[Path], Iterable[str]],
        population_size: int,
        population_multiplier: int,
        tournament_size: int,
        minimize_node_count: bool = True,
        objective_functions: Sequence[Callable[[Tree, lib_types.Tensor], float]] = (average_precision_fitness,),
        objectives: Sequence[Callable[[float, float], bool]] = (maximize,),
        allowed_ops: Sequence[Type[OperatorNode]] = (MEAN, MIN, MAX, WEIGHTED_MEAN, FAR_THRESHOLD, CLOSE_THRESHOLD),
        callbacks: Iterable[Callback] = tuple(),
        backend: Union[str, None] = None,
        seed: int = 0,
        postprocessing_function: Any = _INHERIT_GLOBAL,
        mutation_strength: float = 0.1,
        max_depth: int | None = None,
        max_nodes: int | None = None,
        use_structural_key: bool = False,
        memetic_trials: int = 0,
        complexity_mode: str = "nodes",
        fitness_precision: int | None = None,
        show_progress: bool = True,
    ):
        """Initialize the Okapi evolutionary algorithm.

        Args:
            preds_source: Path to prediction directory or iterable of prediction paths.
            gt_path: Path to ground truth data or iterable matching ``preds_source``.
            population_size: Size of the population to evolve.
            population_multiplier: Multiplier determining offspring generated per iteration.
            tournament_size: Number of trees considered in tournament selection.
            minimize_node_count: Whether Pareto survival minimizes tree complexity.
            objective_functions: Callables computing fitness scalars to optimize.
            objectives: Comparison callables (usually ``maximize`` or ``minimize``).
            allowed_ops: Sequence of operator node classes allowed in evolution.
            callbacks: Iterable of callback objects for monitoring evolution.
            backend: Optional backend name ('numpy', 'torch', or 'pytorch').
            seed: Random seed for reproducibility.
            postprocessing_function: Optional callable applied after each OperatorNode
                (scoped to this engine and its trees without mutating globals). Passing
                ``None`` explicitly binds identity passthrough and ignores any global
                postprocessor; omitting it snapshots the current global postprocessor.
            mutation_strength: Magnitude of parameter mutations (default 0.1).
            max_depth: Optional hard cap on tree depth (levels; root = 1).
            max_nodes: Optional hard cap on total node count.
            use_structural_key: Use exact parameter-preserving deduplication.
            memetic_trials: Optional budgeted local parameter probes per iteration.
            complexity_mode: Complexity proxy ('nodes' or 'dof').
            fitness_precision: Optional decimal rounding for fitness values during
                selection (``None`` keeps full float64 precision).
            show_progress: Whether to display a tqdm progress bar during ``train()``.
        """
        if backend is not None:
            self.backend_name = normalize_backend_name(backend)
        else:
            self.backend_name = current_backend_name()
        if seed is not None:
            np.random.seed(seed)
        # Snapshot the postprocessor at construction time without mutating global state
        # permanently, so other engines and their fitted trees stay isolated (O1).
        # Explicit ``None`` binds identity passthrough rather than inheriting a stale global.
        if postprocessing_function is _INHERIT_GLOBAL:
            self._postprocessing_fn: Callable = _global_postprocessor._postprocessing_function
        elif postprocessing_function is None:
            self._postprocessing_fn = _passthrough
        else:
            self._postprocessing_fn = postprocessing_function

        self.population_size = population_size
        self.population_multiplier = population_multiplier
        self.tournament_size = tournament_size
        self.minimize_node_count = minimize_node_count
        self.mutation_strength = mutation_strength
        self.seed = seed
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        if complexity_mode not in ("nodes", "dof"):
            raise ValueError(f"Unknown complexity_mode: {complexity_mode!r} (expected 'nodes' or 'dof')")
        if fitness_precision is not None and (isinstance(fitness_precision, bool) or fitness_precision < 0):
            raise ValueError("fitness_precision must be a nonnegative integer or None")
        self.use_structural_key = bool(use_structural_key)
        self.memetic_trials = max(0, int(memetic_trials))
        self.complexity_mode = complexity_mode
        self.fitness_precision = fitness_precision
        self.show_progress = bool(show_progress)
        self.total_evaluations = 0

        self.objective_functions = objective_functions
        self.objectives = objectives
        assert len(objectives) == len(objective_functions), "The number of (optimization) objectives and objective functions is not the same"
        self.optimal_point = _get_optimal_point_based_on_list_of_objective_functions(self.objectives)

        self.callbacks = callbacks
        self.allowed_ops = allowed_ops

        with evaluation_context(self.backend_name, self._postprocessing_fn):
            self.train_tensors, self.gt_tensor = self._build_train_tensors(preds_source, gt_path)
            self.ids, self.models = list(self.train_tensors.keys()), list(self.train_tensors.values())
            self._validate_input()

            # state
            self.should_stop = False

            self.population = self._initialize_population()
        self._pending_initial: List[Tree] = []
        self.additional_population: List[Tree] = []  # for potential callbacks
        self.fitnesses: None | npt.NDArray[np.float64] = None

    def _call_hook(self, hook_name):
        """
        Call a specific hook on all registered callbacks.

        Args:
            hook_name: Name of the hook to call
        """
        for callback in self.callbacks:
            getattr(callback, hook_name)(self)

    def _format_fitness(self, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Keep full precision by default; round only when ``fitness_precision`` is set."""
        if self.fitness_precision is None:
            return np.asarray(values, dtype=np.float64)
        return np.asarray(values, dtype=np.float64).round(self.fitness_precision)

    def _bind_context(self, trees: Sequence[Tree]) -> None:
        for tree in trees:
            tree.set_eval_context(self.backend_name, self._postprocessing_fn)

    def _initialize_population(self) -> List[Tree]:
        """Initialize the population of singleton trees and bind engine eval context.

        Returns:
            List of initialized Tree objects.
        """
        logger.info(f"Initializing population with size {self.population_size}")
        population = initialize_individuals(self.train_tensors, self.population_size)
        self._bind_context(population)
        logger.debug(f"Population initialized with {len(population)} individuals")
        return population

    def _calculate_fitnesses(
        self,
        trees: None | List[Tree] = None,
        *,
        max_evals: int | None = None,
    ) -> npt.NDArray[np.float64]:
        """Calculate fitness values for up to ``max_evals`` trees.

        Uses memory-efficient prediction extraction via ``tree.predict()`` inside
        the engine's isolated evaluation context.

        Args:
            trees: List of trees to evaluate. If None, uses the current population.
            max_evals: Optional hard limit on how many trees to evaluate in this call.

        Returns:
            NumPy array of fitness values with shape ``(n_evaluated, n_objectives)``.
        """
        if trees is None:
            trees = self.population
        if max_evals is not None:
            trees = trees[: max(0, max_evals)]
        logger.debug(f"Calculating fitness for {len(trees)} trees")

        fitnesses = np.zeros(shape=(len(trees), len(self.objective_functions)))
        self._bind_context(trees)

        with evaluation_context(self.backend_name, self._postprocessing_fn):
            for tree_idx, tree in enumerate(trees):
                prediction = tree.predict(clear_cache=True)
                self.total_evaluations += 1
                for obj_idx, objective_function in enumerate(self.objective_functions):
                    fitnesses[tree_idx, obj_idx] = objective_function(prediction, self.gt_tensor)

        return fitnesses

    def _remaining_budget(self, max_total_evals: int | None) -> int | None:
        if max_total_evals is None:
            return None
        return max(0, max_total_evals - self.total_evaluations)

    def _score_initial_population(self, remaining: int | None) -> None:
        """Only expose scored trees to Pareto selection. Keep the rest for a later train call."""
        pending = self.population if self.fitnesses is None else self._pending_initial
        batch = pending[:remaining]
        scores = self._format_fitness(self._calculate_fitnesses(batch))
        self._pending_initial = pending[len(batch) :]
        if self.fitnesses is None:
            self.population = batch
            self.fitnesses = scores
        else:
            self.population.extend(batch)
            self.fitnesses = np.vstack([self.fitnesses, scores])

    def run_iteration(self, *, max_total_evals: int | None = None) -> None:
        """Run a single iteration of the evolutionary algorithm.

        Respects ``max_total_evals`` as a hard cap on ``self.total_evaluations``
        across initialization, candidate scoring, and elite memetic probes.

        Args:
            max_total_evals: Optional hard cap on cumulative evaluations for this engine.
        """
        logger.info("Starting evolution iteration")
        rem = self._remaining_budget(max_total_evals)
        if rem == 0:
            return
        if self.fitnesses is None or self._pending_initial:
            self._score_initial_population(rem)
            if self._remaining_budget(max_total_evals) == 0:
                return

        logger.debug("Performing tournament selection and crossover")
        assert self.fitnesses is not None
        assert self.fitnesses.shape[0] == len(self.population)
        crossover_count = self._perform_crossovers(self.fitnesses)
        assert self.fitnesses.shape[0] == len(self.population)
        logger.debug(f"Performed {crossover_count} crossover operations")

        logger.debug("Applying mutations")
        mutation_count = self._mutate_additional_population()
        assert self.fitnesses.shape[0] == len(self.population)
        logger.info(f"Applied {mutation_count} mutations")

        joined_population = self.population + self.additional_population
        self._bind_context(joined_population)
        seen: set[tuple | str] = set()
        unique_indices = []
        for i, tree in enumerate(joined_population):
            key = tree.structural_key() if self.use_structural_key else repr(tree)
            if key not in seen:
                seen.add(key)
                unique_indices.append(i)
        candidate_population = [joined_population[i] for i in unique_indices]
        removed = len(joined_population) - len(candidate_population)

        rem = self._remaining_budget(max_total_evals)
        if rem is not None and rem < len(candidate_population):
            # Deduplication keeps the first occurrence, with parents before children.
            # Seed trees can be duplicates too, so count the parents that actually survived.
            kept = [i for i in unique_indices if i < len(self.population)]
            eval_batch = candidate_population[len(kept) : len(kept) + rem]
            new_fits = self._format_fitness(self._calculate_fitnesses(eval_batch))
            self.population = candidate_population[: len(kept)] + eval_batch
            self.fitnesses = np.vstack([self.fitnesses[kept], new_fits])
        else:
            self.population = candidate_population
            self.fitnesses = self._format_fitness(self._calculate_fitnesses(self.population))
        assert self.fitnesses.shape[0] == len(self.population)

        logger.debug(f"Removed {removed} duplicate trees")
        logger.debug(f"New population size: {len(self.population)}")

        target_size = min(self.population_size, len(self.population))
        self.population, self.fitnesses = choose_pareto_then_proximity(
            self.population,
            self.fitnesses,
            self.objectives,
            target_size,
            self.minimize_node_count,
            complexity_mode=self.complexity_mode,
        )

        if self.memetic_trials > 0:
            rem = self._remaining_budget(max_total_evals)
            if rem is None or rem >= 2:
                self._polish_pareto_elite(max_evals=rem)

        assert self.fitnesses.shape[0] == len(self.population)

        self.additional_population = []

    def _within_caps(self, tree: Tree) -> bool:
        """Return whether ``tree`` respects the configured ``max_depth`` / ``max_nodes`` caps.

        With both caps at their ``None`` default this is always ``True`` (uncapped). When a
        cap is set, variation now selects only cap-legal moves up front (deterministic
        legal-target append + legal-pair crossover), so this is used as a cheap *invariant
        assertion* after each operator rather than a generate-and-reject gate.
        """
        if self.max_nodes is not None and tree.nodes_count > self.max_nodes:
            return False
        if self.max_depth is not None and tree.depth > self.max_depth:
            return False
        return True

    def _perform_crossovers(self, fitnesses: npt.NDArray[np.float64]):
        crossover_count = 0
        target = self.population_multiplier * self.population_size
        while len(self.additional_population) < target:
            idx1, idx2 = tournament_selection_indexes(fitnesses, self.tournament_size, self.optimal_point)
            parent_1, parent_2 = self.population[idx1], self.population[idx2]
            # Caps are honoured by construction: crossover draws only from points whose
            # offspring stay within budget (value root x root is always legal, so a usable
            # pair always exists). No retry/fallback needed; assert the invariant.
            new_tree_1, new_tree_2 = crossover(parent_1, parent_2, max_depth=self.max_depth, max_nodes=self.max_nodes)
            assert self._within_caps(new_tree_1) and self._within_caps(new_tree_2)
            self.additional_population += [new_tree_1, new_tree_2]
            crossover_count += 1
        return crossover_count

    def _mutate_additional_population(self) -> int:
        mutation_count = 0
        trees_to_add = []

        for tree in self.additional_population:
            current_tree = tree

            # Structural mutation
            if np.random.rand() < tree.mutation_chance:
                allowed_mutations = get_allowed_mutations(tree, max_depth=self.max_depth, max_nodes=self.max_nodes)
                if allowed_mutations:
                    chosen_mutation = np.random.choice(np.array(allowed_mutations))
                    logger.trace(f"Applying structural mutation: {chosen_mutation.__name__}")
                    mutated = chosen_mutation(
                        tree,
                        models=self.models,
                        ids=self.ids,
                        allowed_ops=self.allowed_ops,
                        max_depth=self.max_depth,
                        max_nodes=self.max_nodes,
                    )
                    # append draws only cap-legal targets; the shrinking mutations cannot
                    # exceed a cap a within-caps parent already met. So the result is always
                    # within caps -> assert the invariant instead of reverting.
                    assert self._within_caps(mutated)
                    current_tree = mutated
                    mutation_count += 1

            # Parameter mutation (applied to structurally mutated tree if any, else original)
            if np.random.rand() < tree.mutation_chance:
                logger.trace("Applying parameter mutation")
                current_tree = mutate_parameters(current_tree, mutation_strength=self.mutation_strength)
                mutation_count += 1

            # Only add if any mutation occurred
            if current_tree is not tree:
                trees_to_add.append(current_tree)

        self.additional_population.extend(trees_to_add)
        return mutation_count

    def _polish_tree(self, tree: Tree, *, max_evals: int | None = None) -> tuple[Tree, float, bool]:
        """Run up to ``self.memetic_trials`` local parameter probes within ``max_evals``."""
        if tree.param_count == 0:
            return tree, 0.0, False
        if max_evals is not None and max_evals < 2:
            return tree, 0.0, False
        primary_fn = self.objective_functions[0]
        better = self.objectives[0]
        best_tree = tree
        best_tree.set_eval_context(self.backend_name, self._postprocessing_fn)
        with evaluation_context(self.backend_name, self._postprocessing_fn):
            best_score = float(primary_fn(best_tree.predict(clear_cache=True), self.gt_tensor))
        self.total_evaluations += 1
        evals_used = 1
        improved = False
        scales = (self.mutation_strength, self.mutation_strength * 2.5, self.mutation_strength * 0.5)
        for trial in range(self.memetic_trials):
            if max_evals is not None and evals_used >= max_evals:
                break
            cand = best_tree.copy()
            param_ops = [op for op in cand.op_nodes if op.param_count > 0]
            if not param_ops:
                break
            target = param_ops[int(np.random.randint(len(param_ops)))]
            if not target.mutate_params(scales[trial % len(scales)]):
                continue
            with evaluation_context(self.backend_name, self._postprocessing_fn):
                cand_score = float(primary_fn(cand.predict(clear_cache=True), self.gt_tensor))
            self.total_evaluations += 1
            evals_used += 1
            if better(cand_score, best_score):
                best_score = cand_score
                best_tree = cand
                improved = True
        return best_tree, best_score, improved

    def _polish_pareto_elite(self, *, max_evals: int | None = None) -> None:
        """Locally refine one parameterized tree drawn uniformly from the current Pareto front."""
        assert isinstance(self.fitnesses, np.ndarray)
        pareto_trees, _ = choose_pareto(
            self.population,
            self.fitnesses,
            len(self.population),
            self.objectives,
            self.minimize_node_count,
            complexity_mode=self.complexity_mode,
        )
        parametric = [t for t in pareto_trees if t.param_count > 0]
        if not parametric:
            return
        target = parametric[int(np.random.randint(len(parametric)))]
        before_evals = self.total_evaluations
        polished, best_score, improved = self._polish_tree(target, max_evals=max_evals)
        if not improved:
            return
        if self.use_structural_key:
            key = polished.structural_key()
            if any(t.structural_key() == key for t in self.population):
                return
        if len(self.objective_functions) == 1:
            fit_row = self._format_fitness(np.array([[best_score]], dtype=np.float64))
        else:
            left = None if max_evals is None else max_evals - (self.total_evaluations - before_evals)
            if left == 0:
                return
            fit_row = self._format_fitness(self._calculate_fitnesses([polished], max_evals=1))
        self.population = self.population + [polished]
        self.fitnesses = np.vstack([self.fitnesses, fit_row])
        target_size = min(self.population_size, len(self.population))
        self.population, self.fitnesses = choose_pareto_then_proximity(
            self.population,
            self.fitnesses,
            self.objectives,
            target_size,
            self.minimize_node_count,
            complexity_mode=self.complexity_mode,
        )

    def select_pareto_tree(self, *, se_factor: float = 1.0, row_loss_fn=None, complexity_mode: str | None = None):
        """Select the most parsimonious Pareto tree within ``se_factor`` paired SEs of the best."""
        from okapi.selection import select_pareto_1se

        mode = self.complexity_mode if complexity_mode is None else complexity_mode
        with evaluation_context(self.backend_name, self._postprocessing_fn):
            return select_pareto_1se(
                self.pareto_trees,
                self.gt_tensor,
                se_factor=se_factor,
                row_loss_fn=row_loss_fn,
                complexity_mode=mode,
            )

    def train(self, iterations: int, *, max_evaluations: int | None = None) -> None:
        """Run the evolutionary algorithm for up to ``iterations`` generations.

        Args:
            iterations: Maximum number of evolution iterations to run.
            max_evaluations: Optional hard cap on cumulative training evaluations.
                Raising the cap on a later call finishes any pending initial evaluations
                before selecting parents.
        """
        if max_evaluations is not None and max_evaluations <= 0:
            raise ValueError("max_evaluations must be a positive integer or None")
        logger.info(f"Starting evolution with {iterations} iterations")
        self._call_hook("on_evolution_start")

        for i in tqdm.tqdm(range(iterations), disable=not self.show_progress):
            if max_evaluations is not None and self.total_evaluations >= max_evaluations:
                break
            logger.info(f"Generation {i + 1}/{iterations}")
            self._call_hook("on_generation_start")  # possibly move to run_iteration instead
            self.run_iteration(max_total_evals=max_evaluations)
            self._call_hook("on_generation_end")

            if self.should_stop:
                logger.info("Early stopping triggered")
                break

        logger.info("Evolution complete")
        self._call_hook("on_evolution_end")

    def _build_train_tensors(self, preds_source, gt_path):
        """
        Load prediction tensors and ground truth from files.

        Args:
            preds_source: Source of model predictions (path or iterable of paths)
            gt_path: Path to ground truth data

        Returns:
            Tuple of (train_tensors dictionary, ground truth tensor)
        """
        logger.info("Loading prediction tensors and ground truth")
        tensor_paths = []
        if isinstance(preds_source, str):
            preds_source = Path(preds_source)
        if isinstance(preds_source, Path):
            logger.debug(f"Scanning directory for tensors: {preds_source}")
            tensor_paths = list(preds_source.glob("*"))
        elif hasattr(preds_source, "__iter__"):
            marked_paths, all_same = mark_paths(preds_source)
            if all_same:
                if marked_paths[0] == "dir":
                    for pred_source in preds_source:
                        pred_source = Path(pred_source)
                        tensor_paths += list(pred_source.glob("*"))
                elif marked_paths[0] == "file":
                    tensor_paths = list(preds_source)
            else:
                raise ValueError(
                    "preds source must be either path to directory with predictions,"
                    " list of paths to directories with predictions, or list of paths to predictions"
                )

        train_tensors = {}
        for tensor_path in tensor_paths:
            logger.debug(f"Loading tensor: {tensor_path}")
            tensor_id = Path(tensor_path).name
            if tensor_id not in train_tensors:
                train_tensors[tensor_id] = B.load(tensor_path, DEVICE)
            else:
                train_tensors[tensor_id] = B.concat([train_tensors[tensor_id], B.load(tensor_path, DEVICE)])

        logger.debug(f"Loaded {len(train_tensors)} prediction tensors")
        logger.debug(f"Loading ground truth from: {gt_path}")

        gt_tensor: None | Tensor = None
        if isinstance(gt_path, str):
            gt_path = Path(gt_path)
        if isinstance(gt_path, Path):
            if os.path.isdir(gt_path):
                for path in gt_path.glob("*"):
                    if gt_tensor is None:
                        gt_tensor = B.load(path)
                    else:
                        gt_tensor = B.concat([gt_tensor, B.load(path, device=DEVICE)])  # type: ignore
            else:
                gt_tensor = B.load(gt_path)
        elif hasattr(gt_path, "__iter__"):
            for path in gt_path:
                if gt_tensor is None:
                    gt_tensor = B.load(path)
                else:
                    gt_tensor = B.concat([gt_tensor, B.load(path, device=DEVICE)])  # type: ignore
        else:
            raise ValueError(f"{gt_path} is not valid for loading gt")

        logger.info("Tensors loaded successfully")
        return train_tensors, gt_tensor

    def _validate_input(self, fix_swapped: bool = True) -> None:
        """Validate prediction and ground truth tensor shapes, finiteness, and label ranges.

        Args:
            fix_swapped: If True, swaps transposed 2D ground truth tensors to match predictions.

        Raises:
            ValueError: If tensors are empty, nonfinite, misaligned, or contain out-of-range labels.
        """
        logger.info("Validating input tensors")
        if not self.train_tensors:
            raise ValueError("No prediction tensors were loaded")

        shapes = []
        for model_id, tensor in self.train_tensors.items():
            arr = np.asarray(B.to_numpy(tensor))
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Prediction tensor {model_id!r} contains nonfinite values (NaN or Inf)")
            shapes.append(B.shape(tensor))

        if len(set(shapes)) > 1:
            logger.error(f"Tensors have different shapes: {shapes}")
            raise ValueError(f"Tensors have different shapes: {shapes}")

        pred_shape = shapes[0]
        gt_arr = np.asarray(B.to_numpy(self.gt_tensor))
        if not np.all(np.isfinite(gt_arr)):
            raise ValueError("Ground truth tensor contains nonfinite values (NaN or Inf)")
        gt_shape = B.shape(self.gt_tensor)

        logger.debug(f"All prediction tensors have shape: {pred_shape}")
        logger.debug(f"Ground truth tensor has shape: {gt_shape}")

        if not pred_shape or pred_shape[0] <= 0 or gt_arr.size == 0:
            raise ValueError("Prediction and ground truth tensors must be nonempty")

        if gt_shape != pred_shape:
            # Classification labels may be 1D (N,) or (N, 1), but sample count must always match.
            if len(pred_shape) >= 2 and (len(gt_shape) == 1 or (len(gt_shape) == len(pred_shape) and gt_shape[-1] == 1)):
                if gt_shape[0] != pred_shape[0]:
                    raise ValueError(f"Ground truth sample count ({gt_shape[0]}) does not match prediction sample count ({pred_shape[0]})")
            elif fix_swapped and (pred_shape == gt_shape[::-1]) and (len(pred_shape) == 2):
                logger.warning(f"Ground truth tensor dimensions appear to be swapped. Reshaping from {gt_shape} to {pred_shape}")
                self.gt_tensor = B.reshape(self.gt_tensor, pred_shape)
                gt_arr = np.asarray(B.to_numpy(self.gt_tensor))
                gt_shape = B.shape(self.gt_tensor)
                logger.info("Tensor shapes fixed successfully")
            else:
                logger.error(f"Ground truth tensor shape {gt_shape} incompatible with prediction tensor shape {pred_shape}")
                raise ValueError(f"Ground truth tensor has incompatible shape: {gt_shape} vs {pred_shape}")

        # Validate classification labels unconditionally after shape reconciliation,
        # including when gt_shape == pred_shape == (N, 1) or both are 1D (N,).
        is_binary_or_mc_labels = (len(pred_shape) == 2 and (len(gt_shape) == 1 or (len(gt_shape) == 2 and gt_shape[1] == 1))) or (
            len(pred_shape) == 1 and len(gt_shape) == 1
        )
        if is_binary_or_mc_labels:
            if gt_shape[0] != pred_shape[0]:
                raise ValueError(f"Ground truth sample count ({gt_shape[0]}) does not match prediction sample count ({pred_shape[0]})")
            n_classes = 2 if (len(pred_shape) == 1 or pred_shape[1] == 1) else pred_shape[1]
            y_flat = gt_arr.ravel()
            if np.issubdtype(y_flat.dtype, np.floating) and not np.all(np.equal(y_flat, np.floor(y_flat))):
                raise ValueError("Classification labels must be integer class indices")
            y_int = y_flat.astype(np.int64)
            if np.any((y_int < 0) | (y_int >= n_classes)):
                raise ValueError(f"Labels must lie in [0, {n_classes - 1}], got min={y_int.min()}, max={y_int.max()}")

        logger.info("Input validation successful")

    @property
    def pareto_trees(self) -> List[Tree]:
        assert isinstance(self.fitnesses, np.ndarray), "Fitnesses not yet initialized. Did you run any iteration?"
        all_pareto_trees, _ = choose_pareto(
            self.population,
            self.fitnesses,
            len(self.population),
            self.objectives,
            self.minimize_node_count,
            complexity_mode=self.complexity_mode,
        )
        return all_pareto_trees

    @property
    def pareto_fitnesses(self) -> np.ndarray:
        assert isinstance(self.fitnesses, np.ndarray), "Fitnesses not yet initialized. Did you run any iteration?"
        _, pareto_fitnesses = choose_pareto(
            self.population,
            self.fitnesses,
            len(self.population),
            self.objectives,
            self.minimize_node_count,
            complexity_mode=self.complexity_mode,
        )
        return pareto_fitnesses
