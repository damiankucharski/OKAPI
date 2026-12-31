"""Heterogeneous operator-specialized island model for OKAPI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, List, Sequence, Tuple, Type, Union

import numpy as np

import okapi.lib_types as lib_types
from okapi.fitness import average_precision_fitness
from okapi.globals import _INHERIT_GLOBAL, _passthrough
from okapi.globals import postprocessing_function as _global_postprocessor
from okapi.node import OperatorNode, ValueNode
from okapi.okapi import Okapi
from okapi.operators import (
    CLASS_WEIGHTED_LOGIT,
    CLOSE_THRESHOLD,
    FAR_THRESHOLD,
    LOGIT_MEAN,
    MAX,
    MEAN,
    MIN,
    PROB_XOR,
    SPREAD_DAMPENED,
    WEIGHTED_LOGIT_MEAN,
    WEIGHTED_MEAN,
)
from okapi.pareto import maximize, sort_by_optimal_point_proximity
from okapi.population import choose_pareto
from okapi.selection import select_pareto_1se
from okapi.tree import Tree
from okapi.utils import mark_paths

DEFAULT_ISLAND_PALETTES: Tuple[Tuple[Type[OperatorNode], ...], ...] = (
    # Island 0: additive, logit calibration, and class-specialist routing
    (MEAN, WEIGHTED_MEAN, LOGIT_MEAN, WEIGHTED_LOGIT_MEAN, CLASS_WEIGHTED_LOGIT),
    # Island 1: pure structural gates and cutoff switches
    (MEAN, MIN, MAX, FAR_THRESHOLD, CLOSE_THRESHOLD),
    # Island 2: nonlinear dispersion dampening, probabilistic XOR, and hybrids
    (MEAN, MIN, MAX, WEIGHTED_LOGIT_MEAN, FAR_THRESHOLD, CLOSE_THRESHOLD, SPREAD_DAMPENED, PROB_XOR),
)

DEFAULT_MAX_WIDE_SEED_INPUTS = 8
DEFAULT_MAX_RANDOM_SEED_INPUTS = 6
_WIDE_SEED_OPERATORS = (CLASS_WEIGHTED_LOGIT, SPREAD_DAMPENED, WEIGHTED_LOGIT_MEAN, LOGIT_MEAN)


def _count_distinct_models(preds_source: Union[Path, str, Iterable[Path], Iterable[str]]) -> int:
    """Count distinct model IDs that ``Okapi._build_train_tensors`` will load."""
    if isinstance(preds_source, (str, Path)):
        paths = list(Path(preds_source).glob("*"))
    else:
        source_list = [Path(p) for p in preds_source]
        marked, all_same = mark_paths(source_list)
        if not all_same:
            raise ValueError("preds_source entries must all be files or all be directories")
        if marked and marked[0] == "dir":
            paths = [p for d in source_list for p in d.glob("*")]
        else:
            paths = source_list
    return len({p.name for p in paths})


def _seed_island_population(
    island: Okapi,
    rng: np.random.Generator,
    n_seeds: int,
    *,
    max_wide_inputs: int = DEFAULT_MAX_WIDE_SEED_INPUTS,
    max_random_inputs: int = DEFAULT_MAX_RANDOM_SEED_INPUTS,
) -> None:
    """Append diverse shallow trees to an island while preserving its initial single-model trees."""
    ids, models = island.ids, island.models
    k = len(ids)
    max_inputs = min(k, max_wide_inputs) if island.max_nodes is None else min(k, max_wide_inputs, island.max_nodes - 1)
    if max_inputs < 2 or (island.max_depth is not None and island.max_depth < 3):
        return
    ops = list(island.allowed_ops)
    seeds: List[Tree] = []
    # Include one wide pool seed per wide-friendly operator so dispersion/class-weight nodes
    # immediately see multiple base models without waiting for incremental appends.
    wide_size = min(k, max_inputs)
    if wide_size >= 3:
        for op_cls in ops:
            if op_cls in _WIDE_SEED_OPERATORS:
                pick = np.arange(wide_size) if wide_size == k else rng.choice(k, size=wide_size, replace=False)
                root = ValueNode(None, models[int(pick[0])], ids[int(pick[0])])
                children = [ValueNode(None, models[int(j)], ids[int(j)]) for j in pick[1:]]
                root.add_child(op_cls.create_node(children))
                seeds.append(Tree.create_tree_from_root(root))
    hi = min(max_inputs, max_random_inputs)
    for _ in range(n_seeds):
        size = int(rng.integers(2, hi + 1))
        pick = rng.choice(k, size=size, replace=False)
        root = ValueNode(None, models[int(pick[0])], ids[int(pick[0])])
        children = [ValueNode(None, models[int(j)], ids[int(j)]) for j in pick[1:]]
        op_cls = ops[int(rng.integers(len(ops)))]
        root.add_child(op_cls.create_node(children))
        seeds.append(Tree.create_tree_from_root(root))
    island._bind_context(seeds)
    island.population += seeds
    island.fitnesses = None


class HeterogeneousIslandOkapi:
    """Run multiple operator-specialized OKAPI islands with periodic ring migration.

    Separating additive/logit operators, gate/switch operators, and dispersion/XOR
    operators onto distinct islands prevents a large operator palette from diluting
    search on simple rules while periodic migration allows cross-paradigm hybrids.
    All islands share a unified Pareto archive and 1-SE selection on the fitting split.
    """

    def __init__(
        self,
        preds_source: Union[Path, str, Iterable[Path], Iterable[str]],
        gt_path: Union[Path, str, Iterable[Path], Iterable[str]],
        *,
        palettes: Sequence[Sequence[Type[OperatorNode]]] = DEFAULT_ISLAND_PALETTES,
        population_size: int = 12,
        population_multiplier: int = 2,
        tournament_size: int = 3,
        minimize_complexity: bool = True,
        objective_functions: Sequence[Callable[[Tree, lib_types.Tensor], float]] = (average_precision_fitness,),
        objectives: Sequence[Callable[[float, float], bool]] = (maximize,),
        backend: Union[str, None] = None,
        seed: int = 0,
        postprocessing_function: Any = _INHERIT_GLOBAL,
        mutation_strength: float = 0.1,
        max_depth: int | None = None,
        max_nodes: int | None = 25,
        migration_interval: int = 10,
        migration_count: int = 1,
        memetic_trials: int = 0,
        complexity_mode: str = "dof",
        fitness_precision: int | None = None,
        n_seeds_per_island: int = 10,
        max_wide_seed_inputs: int = DEFAULT_MAX_WIDE_SEED_INPUTS,
        max_random_seed_inputs: int = DEFAULT_MAX_RANDOM_SEED_INPUTS,
    ):
        if not palettes:
            raise ValueError("Provide at least one island operator palette")
        self.palettes = tuple(tuple(p) for p in palettes)
        self.migration_interval = max(1, int(migration_interval))
        self.migration_count = max(1, int(migration_count))
        self.minimize_complexity = minimize_complexity
        self.complexity_mode = complexity_mode
        self.objectives = tuple(objectives)
        # Resolve once so explicit None always binds identity passthrough on every island,
        # while omitting the argument snapshots the current global postprocessor.
        if postprocessing_function is _INHERIT_GLOBAL:
            resolved_pf: Callable = _global_postprocessor._postprocessing_function
        elif postprocessing_function is None:
            resolved_pf = _passthrough
        else:
            resolved_pf = postprocessing_function
        # Okapi seeds one singleton tree per model; cap initial population_size to distinct model count
        # before diverse island seeding appends shallow multi-model trees alongside those singletons.
        n_available = _count_distinct_models(preds_source)
        init_pop = max(2, min(population_size, n_available))
        init_tourn = max(2, min(tournament_size, init_pop))
        self.islands: List[Okapi] = []
        for idx, ops in enumerate(self.palettes):
            island = Okapi(
                preds_source=preds_source,
                gt_path=gt_path,
                population_size=init_pop,
                population_multiplier=population_multiplier,
                tournament_size=init_tourn,
                minimize_node_count=minimize_complexity,
                objective_functions=objective_functions,
                objectives=objectives,
                allowed_ops=ops,
                backend=backend,
                seed=seed + 1009 * idx,
                postprocessing_function=resolved_pf,
                mutation_strength=mutation_strength,
                max_depth=max_depth,
                max_nodes=max_nodes,
                use_structural_key=True,
                memetic_trials=memetic_trials,
                complexity_mode=complexity_mode,
                fitness_precision=fitness_precision,
                show_progress=False,
            )
            _seed_island_population(
                island,
                np.random.default_rng(seed + 1009 * idx + 17),
                n_seeds_per_island,
                max_wide_inputs=max_wide_seed_inputs,
                max_random_inputs=max_random_seed_inputs,
            )
            island.population_size = max(init_pop, min(population_size, len(island.population)))
            island.tournament_size = max(2, min(tournament_size, island.population_size))
            self.islands.append(island)

    @property
    def gt_tensor(self):
        return self.islands[0].gt_tensor

    @property
    def total_evaluations(self) -> int:
        return sum(isl.total_evaluations for isl in self.islands)

    @property
    def evaluations_per_island(self) -> List[int]:
        """Return training evaluation counts for each island in order."""
        return [isl.total_evaluations for isl in self.islands]

    def _migrate_ring(self) -> None:
        if len(self.islands) < 2:
            return
        migrants_per_island: List[List[Tree]] = []
        for isl in self.islands:
            if isl.fitnesses is None:
                migrants_per_island.append([])
                continue
            p_trees = isl.pareto_trees
            p_fits = np.asarray(isl.pareto_fitnesses)
            _, ranked = sort_by_optimal_point_proximity(p_fits, self.objectives)
            top_indices = ranked[: self.migration_count]
            migrants_per_island.append([p_trees[int(i)].copy() for i in top_indices])
        for idx, target in enumerate(self.islands):
            donors = migrants_per_island[(idx - 1) % len(self.islands)]
            existing_keys = {t.structural_key() for t in target.population}
            for donor in donors:
                key = donor.structural_key()
                if key not in existing_keys:
                    donor.set_eval_context(target.backend_name, target._postprocessing_fn)
                    target.additional_population.append(donor)
                    existing_keys.add(key)

    def train(self, iterations: int, *, max_evaluations: int | None = None) -> None:
        """Evolve all islands in lockstep with periodic ring migration and a hard eval cap.

        Args:
            iterations: Maximum number of generations across all islands.
            max_evaluations: Optional hard limit on cumulative training evaluations across
                all islands (never exceeded by initialization, evolution, or memetics).
        """
        if max_evaluations is not None and max_evaluations <= 0:
            raise ValueError("max_evaluations must be a positive integer or None")
        for gen in range(1, iterations + 1):
            for isl in self.islands:
                if max_evaluations is not None:
                    remaining = max_evaluations - self.total_evaluations
                    if remaining <= 0:
                        return
                    isl.run_iteration(max_total_evals=isl.total_evaluations + remaining)
                else:
                    isl.run_iteration()
            if gen % self.migration_interval == 0 and gen < iterations:
                self._migrate_ring()

    @property
    def pareto_trees(self) -> List[Tree]:
        trees, _ = self._merged_pareto()
        return trees

    @property
    def pareto_fitnesses(self) -> np.ndarray:
        _, fits = self._merged_pareto()
        return fits

    def _merged_pareto(self) -> Tuple[List[Tree], np.ndarray]:
        all_trees: List[Tree] = []
        all_fits: List[np.ndarray] = []
        seen = set()
        for isl in self.islands:
            if isl.fitnesses is None:
                continue
            p_trees = isl.pareto_trees
            p_fits = np.asarray(isl.pareto_fitnesses)
            for tree, fit in zip(p_trees, p_fits, strict=True):
                key = tree.structural_key()
                if key not in seen:
                    seen.add(key)
                    all_trees.append(tree)
                    all_fits.append(fit)
        if not all_trees:
            raise RuntimeError("No islands have been evaluated yet. Run train() first.")
        fits_arr = np.vstack(all_fits)
        return choose_pareto(
            all_trees,
            fits_arr,
            len(all_trees),
            self.objectives,
            self.minimize_complexity,
            complexity_mode=self.complexity_mode,
        )

    def select_pareto_tree(self, *, se_factor: float = 1.0, row_loss_fn=None, complexity_mode: str | None = None) -> Tuple[Tree, dict]:
        """Select from the unified multi-island Pareto front using the paired 1-SE rule."""
        from okapi.globals import evaluation_context

        mode = self.complexity_mode if complexity_mode is None else complexity_mode
        first = self.islands[0]
        with evaluation_context(first.backend_name, first._postprocessing_fn):
            return select_pareto_1se(
                self.pareto_trees,
                self.gt_tensor,
                se_factor=se_factor,
                row_loss_fn=row_loss_fn,
                complexity_mode=mode,
            )
