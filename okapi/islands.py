"""Heterogeneous operator-specialized island model for OKAPI."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, List, Sequence, Tuple, Type, Union

import numpy as np

import okapi.lib_types as lib_types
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
from okapi.pareto import maximize
from okapi.population import choose_pareto
from okapi.selection import select_pareto_1se
from okapi.tree import Tree

DEFAULT_ISLAND_PALETTES: Tuple[Tuple[Type[OperatorNode], ...], ...] = (
    # Island 0: additive, logit calibration, and class-specialist routing
    (MEAN, WEIGHTED_MEAN, LOGIT_MEAN, WEIGHTED_LOGIT_MEAN, CLASS_WEIGHTED_LOGIT),
    # Island 1: pure structural gates and cutoff switches
    (MEAN, MIN, MAX, FAR_THRESHOLD, CLOSE_THRESHOLD),
    # Island 2: nonlinear dispersion dampening, probabilistic XOR, and hybrids
    (MEAN, MIN, MAX, WEIGHTED_LOGIT_MEAN, FAR_THRESHOLD, CLOSE_THRESHOLD, SPREAD_DAMPENED, PROB_XOR),
)


def _seed_island_population(island: Okapi, rng: np.random.Generator, n_seeds: int) -> None:
    """Seed an island with diverse shallow trees drawn strictly from its own operator palette."""
    ids, models = island.ids, island.models
    k = len(ids)
    max_inputs = min(k, 8) if island.max_nodes is None else min(k, 8, island.max_nodes - 1)
    if max_inputs < 2 or (island.max_depth is not None and island.max_depth < 3):
        return
    ops = list(island.allowed_ops)
    seeds: List[Tree] = []
    # Include one wide pool seed per wide-friendly operator so dispersion/class-weight nodes
    # immediately see multiple base models without waiting for incremental appends.
    wide_size = min(k, max_inputs)
    if wide_size >= 3:
        for op_cls in ops:
            if op_cls in (CLASS_WEIGHTED_LOGIT, SPREAD_DAMPENED, WEIGHTED_LOGIT_MEAN, LOGIT_MEAN):
                pick = np.arange(wide_size) if wide_size == k else rng.choice(k, size=wide_size, replace=False)
                root = ValueNode(None, models[int(pick[0])], ids[int(pick[0])])
                children = [ValueNode(None, models[int(j)], ids[int(j)]) for j in pick[1:]]
                root.add_child(op_cls.create_node(children))
                seeds.append(Tree.create_tree_from_root(root))
    for _ in range(n_seeds):
        hi = min(max_inputs, 6)
        size = int(rng.integers(2, hi + 1))
        pick = rng.choice(k, size=size, replace=False)
        root = ValueNode(None, models[int(pick[0])], ids[int(pick[0])])
        children = [ValueNode(None, models[int(j)], ids[int(j)]) for j in pick[1:]]
        op_cls = ops[int(rng.integers(len(ops)))]
        root.add_child(op_cls.create_node(children))
        seeds.append(Tree.create_tree_from_root(root))
    island.population += seeds
    island.population_size = max(island.population_size, min(len(island.population), island.population_size + 4))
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
        minimize_node_count: bool = True,
        objective_functions: Sequence[Callable[[Tree, lib_types.Tensor], float]] = (),
        objectives: Sequence[Callable[[float, float], bool]] = (maximize,),
        backend: Union[str, None] = None,
        seed: int = 0,
        postprocessing_function=None,
        mutation_strength: float = 0.1,
        max_depth: int | None = None,
        max_nodes: int | None = 25,
        migration_interval: int = 10,
        memetic_trials: int = 0,
        memetic_mode: str = "elite",
        complexity_mode: str = "dof",
        use_structural_key: bool = True,
        n_seeds_per_island: int = 10,
    ):
        if not palettes:
            raise ValueError("Provide at least one island operator palette")
        self.palettes = tuple(tuple(p) for p in palettes)
        self.migration_interval = max(1, int(migration_interval))
        self.minimize_node_count = minimize_node_count
        self.complexity_mode = complexity_mode
        self.memetic_mode = memetic_mode
        self.use_structural_key = bool(use_structural_key)
        self.objectives = tuple(objectives)
        # Okapi seeds one singleton tree per model; cap initial population_size to model count
        # before diverse island seeding expands the population up to target population_size.
        n_available = len(list(Path(preds_source).glob("*"))) if isinstance(preds_source, (str, Path)) else len(list(preds_source))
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
                minimize_node_count=minimize_node_count,
                objective_functions=objective_functions,
                objectives=objectives,
                allowed_ops=ops,
                backend=backend if idx == 0 else None,
                seed=seed + 1009 * idx,
                postprocessing_function=postprocessing_function if idx == 0 else None,
                mutation_strength=mutation_strength,
                max_depth=max_depth,
                max_nodes=max_nodes,
                use_structural_key=self.use_structural_key,
                memetic_trials=memetic_trials,
                memetic_mode=memetic_mode,
                complexity_mode=complexity_mode,
                show_progress=False,
            )
            _seed_island_population(island, np.random.default_rng(seed + 1009 * idx + 17), n_seeds_per_island)
            island.population_size = max(init_pop, min(population_size, len(island.population)))
            island.tournament_size = max(2, min(tournament_size, island.population_size))
            self.islands.append(island)

    @property
    def gt_tensor(self):
        return self.islands[0].gt_tensor

    @property
    def total_evaluations(self) -> int:
        return sum(isl.total_evaluations for isl in self.islands)

    def _migrate_ring(self) -> None:
        if len(self.islands) < 2:
            return
        migrants: List[Tree] = []
        for isl in self.islands:
            p_trees = isl.pareto_trees
            p_fits = np.asarray(isl.pareto_fitnesses)
            best_i = int(np.argmax(p_fits[:, 0]))
            migrants.append(p_trees[best_i].copy())
        for idx, target in enumerate(self.islands):
            donor = migrants[(idx - 1) % len(self.islands)]
            existing_keys = {t.structural_key() for t in target.population}
            if donor.structural_key() not in existing_keys:
                target.additional_population.append(donor)

    def train(self, iterations: int, *, max_evaluations: int | None = None) -> None:
        """Evolve all islands in lockstep with periodic ring migration and optional eval budget."""
        for gen in range(1, iterations + 1):
            for isl in self.islands:
                if max_evaluations is not None and self.total_evaluations >= max_evaluations:
                    return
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
            p_trees = isl.pareto_trees
            p_fits = np.asarray(isl.pareto_fitnesses)
            for tree, fit in zip(p_trees, p_fits):
                key = tree.structural_key()
                if key not in seen:
                    seen.add(key)
                    all_trees.append(tree)
                    all_fits.append(fit)
        fits_arr = np.vstack(all_fits)
        return choose_pareto(
            all_trees,
            fits_arr,
            len(all_trees),
            self.objectives,
            self.minimize_node_count,
            complexity_mode=self.complexity_mode,
        )

    def select_pareto_tree(self, *, se_factor: float = 1.0, row_loss_fn=None, complexity_mode: str | None = None) -> Tuple[Tree, dict]:
        """Select from the unified multi-island Pareto front using the paired 1-SE rule."""
        mode = self.complexity_mode if complexity_mode is None else complexity_mode
        return select_pareto_1se(
            self.pareto_trees,
            self.gt_tensor,
            se_factor=se_factor,
            row_loss_fn=row_loss_fn,
            complexity_mode=mode,
        )
