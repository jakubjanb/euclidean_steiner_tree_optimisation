from __future__ import annotations

import concurrent.futures
import logging
import time
from dataclasses import dataclass
from typing import Callable

from steiner.types import Point, SteinerTree
from steiner.geometry import centroid, distance, minimum_spanning_tree, total_tree_length
from steiner.topology import generate_full_topologies
from steiner.optimizer import optimize_topology

logger = logging.getLogger(__name__)


@dataclass
class SolverResult:
    """Full solver output with metadata."""

    best_tree: SteinerTree
    mst_tree: SteinerTree
    mst_length: float
    steiner_length: float
    savings_percent: float
    top_k_trees: list[SteinerTree]
    n_cities: int
    n_topologies_checked: int
    n_topologies_succeeded: int
    best_topology_index: int
    elapsed_seconds: float

    @property
    def is_steiner_better_than_mst(self) -> bool:
        """Whether the Steiner tree is strictly shorter than the MST."""
        return self.steiner_length < self.mst_length - 1e-8

    def summary(self) -> str:
        """Human-readable summary of the result."""
        lines = [
            "Steiner Tree Solver Result",
            "=" * 40,
            f"Cities: {self.n_cities}",
            f"Topologies checked: {self.n_topologies_checked}",
            f"Time: {self.elapsed_seconds:.2f}s",
            "",
            f"MST length:     {self.mst_length:.6f}",
            f"Steiner length: {self.steiner_length:.6f}",
            f"Savings:        {self.savings_percent:.2f}%",
            "",
            f"Steiner points: {len(self.best_tree.steiner_points)}",
        ]
        for i, sp in enumerate(self.best_tree.steiner_points):
            lines.append(f"  S{i}: ({sp.x:.4f}, {sp.y:.4f})")
        return "\n".join(lines)


def _optimize_single_topology(
    args: tuple,
) -> tuple[int, SteinerTree | None]:
    """Picklable wrapper for :func:`optimize_topology`.

    Args:
        args: ``(index, terminals, topology, n_restarts, seed)``.

    Returns:
        ``(index, result)`` where *result* may be ``None`` on failure.
    """
    idx, terminals, topo, n_restarts, seed = args
    try:
        result = optimize_topology(terminals, topo, n_restarts, seed)
        return (idx, result)
    except Exception as e:
        logger.error("Topology %d failed: %s", idx, e)
        return (idx, None)


def solve_steiner_tree(
    cities: list[tuple[float, float]],
    n_restarts: int = 10,
    max_workers: int | None = None,
    seed: int | None = None,
    callback: Callable | None = None,
) -> SolverResult:
    """Find the Euclidean Steiner Minimum Tree for a set of cities.

    Enumerates every full Steiner topology, optimises each one, and
    returns the globally shortest tree together with MST comparison
    and metadata.

    Args:
        cities: City coordinates as ``(x, y)`` tuples (2-7 cities).
        n_restarts: Random restarts per topology (passed to optimizer).
        max_workers: Parallel workers.  ``1`` = sequential (easier to debug),
            ``None`` = automatic (``os.cpu_count()``).
        seed: RNG seed for reproducibility.  Each topology gets sub-seed
            ``seed + topology_index``.
        callback: Optional ``(topo_idx, total, current_best, this_length)``
            called after each topology is optimised.

    Returns:
        A :class:`SolverResult` (never ``None`` — MST is the fallback).

    Raises:
        ValueError: If fewer than 2 or more than 7 cities are given.

    Example:
        >>> result = solve_steiner_tree([(0,0), (1,0), (1,1), (0,1)])
        >>> print(f"Length: {result.steiner_length:.4f}")
        Length: 2.7321
        >>> print(f"Savings vs MST: {result.savings_percent:.1f}%")
        Savings vs MST: 8.9%
    """
    t_start = time.time()

    # --- validation ---
    n = len(cities)
    if n < 2:
        raise ValueError("Need at least 2 cities")
    if n > 7:
        raise ValueError("Maximum 7 cities supported")

    terminals = [Point(x, y) for x, y in cities]

    # Duplicate check
    for i in range(n):
        for j in range(i + 1, n):
            if distance(terminals[i], terminals[j]) < 1e-10:
                logger.warning(
                    "Duplicate cities detected: %d and %d at (%s, %s)",
                    i, j, terminals[i].x, terminals[i].y,
                )

    # --- MST baseline ---
    mst_edges, mst_length = minimum_spanning_tree(terminals)
    mst_tree = SteinerTree(
        terminals=list(terminals),
        steiner_points=[],
        edges=mst_edges,
        total_length=mst_length,
    )
    logger.info("MST length: %.6f", mst_length)

    # --- special case n=2 ---
    if n == 2:
        elapsed = time.time() - t_start
        return SolverResult(
            best_tree=mst_tree,
            mst_tree=mst_tree,
            mst_length=mst_length,
            steiner_length=mst_length,
            savings_percent=0.0,
            top_k_trees=[mst_tree],
            n_cities=n,
            n_topologies_checked=1,
            n_topologies_succeeded=1,
            best_topology_index=0,
            elapsed_seconds=elapsed,
        )

    # --- generate topologies ---
    topologies = generate_full_topologies(n)
    n_topos = len(topologies)
    logger.info("Solving Steiner tree for %d cities, %d topologies", n, n_topos)

    # --- optimise ---
    results: list[tuple[int, SteinerTree | None]] = []

    if max_workers == 1:
        # Sequential
        current_best = float("inf")
        for i, topo in enumerate(topologies):
            topo_seed = (seed + i) if seed is not None else None
            try:
                result = optimize_topology(terminals, topo, n_restarts, topo_seed)
            except Exception as e:
                logger.error("Topology %d failed: %s", i, e)
                result = None
            results.append((i, result))

            this_length = result.total_length if result else float("inf")
            if this_length < current_best:
                current_best = this_length
            logger.info(
                "Topology %d/%d: length=%.6f (best so far: %.6f)",
                i + 1, n_topos, this_length, current_best,
            )
            if callback and result:
                callback(i, n_topos, current_best, result.total_length)
    else:
        # Parallel
        task_args = []
        for i, topo in enumerate(topologies):
            topo_seed = (seed + i) if seed is not None else None
            task_args.append((i, terminals, topo, n_restarts, topo_seed))

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers
        ) as executor:
            futures = {
                executor.submit(_optimize_single_topology, args): args[0]
                for args in task_args
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    idx, result = future.result()
                except Exception as e:
                    idx = futures[future]
                    logger.error("Topology %d failed: %s", idx, e)
                    result = None
                results.append((idx, result))

    # --- pick best ---
    succeeded = [(i, r) for i, r in results if r is not None]
    n_succeeded = len(succeeded)

    if not succeeded:
        logger.warning("All topologies failed — falling back to MST")
        best_tree = mst_tree
        best_idx = -1
    else:
        succeeded.sort(key=lambda t: t[1].total_length)
        best_idx, best_tree = succeeded[0]

        # Fall back to MST if it's shorter
        if mst_length < best_tree.total_length - 1e-10:
            best_tree = mst_tree
            best_idx = -1

    steiner_length = best_tree.total_length
    savings = max(0.0, (mst_length - steiner_length) / mst_length * 100) if mst_length > 0 else 0.0

    # top-k
    top_k: list[SteinerTree] = []
    if succeeded:
        for _, r in succeeded[:3]:
            top_k.append(r)
    if not top_k:
        top_k = [mst_tree]

    elapsed = time.time() - t_start

    solver_result = SolverResult(
        best_tree=best_tree,
        mst_tree=mst_tree,
        mst_length=mst_length,
        steiner_length=steiner_length,
        savings_percent=savings,
        top_k_trees=top_k,
        n_cities=n,
        n_topologies_checked=n_topos,
        n_topologies_succeeded=n_succeeded,
        best_topology_index=best_idx,
        elapsed_seconds=elapsed,
    )

    logger.info(solver_result.summary())
    return solver_result


def solve_steiner_tree_sequential(
    cities: list[tuple[float, float]],
    n_restarts: int = 10,
    seed: int | None = None,
) -> SolverResult:
    """Convenience wrapper that runs :func:`solve_steiner_tree` sequentially.

    Equivalent to ``solve_steiner_tree(..., max_workers=1)``.

    Args:
        cities: City coordinates.
        n_restarts: Random restarts per topology.
        seed: RNG seed.

    Returns:
        :class:`SolverResult`.

    Example:
        >>> result = solve_steiner_tree_sequential([(0,0),(1,0),(1,1),(0,1)])
    """
    return solve_steiner_tree(cities, n_restarts=n_restarts, max_workers=1, seed=seed)


def compare_methods(
    cities: list[tuple[float, float]],
    seed: int | None = None,
) -> dict[str, float]:
    """Compare the Steiner tree against naive baselines.

    Methods compared:
    - **steiner**: optimal Euclidean Steiner tree.
    - **mst**: minimum spanning tree.
    - **star**: star from centroid (hub-and-spoke).
    - **nn_tour**: nearest-neighbour Hamiltonian cycle.

    Args:
        cities: City coordinates.
        seed: RNG seed passed to the solver.

    Returns:
        ``{method_name: total_length}``.

    Example:
        >>> comp = compare_methods([(0,0),(1,0),(1,1),(0,1)])
        >>> comp["steiner"] < comp["mst"]
        True
    """
    terminals = [Point(x, y) for x, y in cities]
    n = len(terminals)

    # Steiner
    result = solve_steiner_tree(cities, n_restarts=5, max_workers=1, seed=seed)

    # MST
    _, mst_length = minimum_spanning_tree(terminals)

    # Star from centroid
    ctr = centroid(terminals)
    star_length = sum(distance(ctr, t) for t in terminals)

    # Nearest-neighbour tour
    visited = [0]
    nn_total = 0.0
    remaining = set(range(1, n))
    while remaining:
        last = visited[-1]
        nearest = min(remaining, key=lambda i: distance(terminals[last], terminals[i]))
        nn_total += distance(terminals[last], terminals[nearest])
        visited.append(nearest)
        remaining.remove(nearest)
    nn_total += distance(terminals[visited[-1]], terminals[visited[0]])

    return {
        "steiner": result.steiner_length,
        "mst": mst_length,
        "star": star_length,
        "nn_tour": nn_total,
    }
