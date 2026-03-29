from __future__ import annotations

import logging
import math

import numpy as np
from scipy.optimize import minimize

from steiner.types import Point, SteinerTopology, SteinerTree
from steiner.geometry import (
    angles_at_node,
    centroid,
    distance,
    gradient_total_length,
    total_tree_length,
)

logger = logging.getLogger(__name__)


def _weiszfeld_iteration(
    all_points: list[Point],
    edges: list[tuple[int, int]],
    steiner_indices: list[int],
    max_iter: int = 500,
    tol: float = 1e-10,
) -> list[Point]:
    """Run Weiszfeld (Gauss-Seidel) iteration on Steiner point positions.

    Each Steiner point is iteratively moved to the weighted mean of its
    neighbours, where the weights are the inverse distances.  Updates are
    applied in-place on a working copy (Gauss-Seidel style) so that later
    points in the same sweep already see updated positions.

    Args:
        all_points: All points (terminals + Steiner).  **Not modified.**
        edges: Edge list.
        steiner_indices: Global indices of Steiner points in *all_points*.
        max_iter: Maximum number of sweeps.
        tol: Convergence threshold on the largest single-point shift.

    Returns:
        Optimised Steiner point positions (same order as *steiner_indices*).

    Example:
        >>> pts = [Point(0,0), Point(1,0), Point(0.5,0.866), Point(0.5,0.5)]
        >>> _weiszfeld_iteration(pts, [(0,3),(1,3),(2,3)], [3])
        [Point(x=0.5, y=0.2887...)]
    """
    # Work on a mutable copy
    pts = [Point(p.x, p.y) for p in all_points]

    # Pre-compute adjacency for Steiner nodes
    neighbors_map: dict[int, list[int]] = {}
    for s_idx in steiner_indices:
        nbs: list[int] = []
        for a, b in edges:
            if a == s_idx:
                nbs.append(b)
            elif b == s_idx:
                nbs.append(a)
        neighbors_map[s_idx] = nbs

    for _ in range(max_iter):
        max_shift = 0.0

        for s_idx in steiner_indices:
            cur = pts[s_idx]
            nbs = neighbors_map[s_idx]

            wx, wy, w_sum = 0.0, 0.0, 0.0
            skip = False
            for nb_idx in nbs:
                nb = pts[nb_idx]
                d = math.hypot(cur.x - nb.x, cur.y - nb.y)
                if d < 1e-12:
                    skip = True
                    break
                inv_d = 1.0 / d
                wx += nb.x * inv_d
                wy += nb.y * inv_d
                w_sum += inv_d

            if skip:
                continue

            nx, ny = wx / w_sum, wy / w_sum
            shift = math.hypot(nx - cur.x, ny - cur.y)
            max_shift = max(max_shift, shift)
            pts[s_idx] = Point(nx, ny)

        if max_shift < tol:
            break

    return [pts[i] for i in steiner_indices]


def _scipy_optimize(
    terminals: list[Point],
    steiner_start: list[Point],
    edges: list[tuple[int, int]],
    steiner_indices: list[int],
) -> tuple[list[Point], float]:
    """Refine Steiner point positions with L-BFGS-B.

    Args:
        terminals: Fixed terminal points.
        steiner_start: Initial Steiner point positions.
        edges: Edge list.
        steiner_indices: Global indices of Steiner points.

    Returns:
        ``(optimised_steiner_points, total_length)``.

    Example:
        >>> pts, length = _scipy_optimize(terms, [Point(0.5,0.5)], edges, [3])
    """
    n_steiner = len(steiner_indices)

    x0 = np.empty(2 * n_steiner)
    for i, sp in enumerate(steiner_start):
        x0[2 * i] = sp.x
        x0[2 * i + 1] = sp.y

    def _build(x_vec: np.ndarray) -> list[Point]:
        pts = list(terminals)
        for i in range(n_steiner):
            pts.append(Point(float(x_vec[2 * i]), float(x_vec[2 * i + 1])))
        return pts

    def objective(x_vec: np.ndarray) -> float:
        return total_tree_length(_build(x_vec), edges)

    def gradient(x_vec: np.ndarray) -> np.ndarray:
        return gradient_total_length(_build(x_vec), edges, steiner_indices)

    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        jac=gradient,
        options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-12},
    )

    optimized: list[Point] = []
    for i in range(n_steiner):
        optimized.append(Point(float(result.x[2 * i]), float(result.x[2 * i + 1])))

    return optimized, float(result.fun)


def _generate_start_points(
    terminals: list[Point],
    n_steiner: int,
    n_restarts: int,
    rng: np.random.Generator,
) -> list[list[Point]]:
    """Generate diverse starting positions for multi-start optimisation.

    Strategies (in order):
    1. All Steiner points at the centroid.
    2. Jittered centroid (Gaussian noise).
    3. Random positions inside an expanded bounding box.

    Args:
        terminals: Terminal points.
        n_steiner: Number of Steiner points to place.
        n_restarts: How many starting configurations to produce.
        rng: Numpy random generator for reproducibility.

    Returns:
        List of *n_restarts* lists, each containing *n_steiner* ``Point`` objects.

    Example:
        >>> rng = np.random.default_rng(42)
        >>> starts = _generate_start_points(terms, 2, 5, rng)
        >>> len(starts)
        5
    """
    ctr = centroid(terminals)

    xs = [p.x for p in terminals]
    ys = [p.y for p in terminals]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    dx = max(max_x - min_x, 1e-6)
    dy = max(max_y - min_y, 1e-6)
    margin_x, margin_y = 0.1 * dx, 0.1 * dy

    max_spread = max(
        distance(terminals[i], terminals[j])
        for i in range(len(terminals))
        for j in range(i + 1, len(terminals))
    )
    sigma = 0.3 * max_spread

    starts: list[list[Point]] = []

    # Strategy 1: centroid
    starts.append([Point(ctr.x, ctr.y) for _ in range(n_steiner)])

    for k in range(1, n_restarts):
        if k < n_restarts // 2:
            # Strategy 2: jittered centroid
            pts = [
                Point(
                    ctr.x + float(rng.normal(0, sigma)),
                    ctr.y + float(rng.normal(0, sigma)),
                )
                for _ in range(n_steiner)
            ]
        else:
            # Strategy 3: random in bounding box
            pts = [
                Point(
                    float(rng.uniform(min_x - margin_x, max_x + margin_x)),
                    float(rng.uniform(min_y - margin_y, max_y + margin_y)),
                )
                for _ in range(n_steiner)
            ]
        starts.append(pts)

    return starts


def _is_degenerate(
    terminals: list[Point],
    steiner_points: list[Point],
    edges: list[tuple[int, int]],
    tol: float = 1e-6,
) -> bool:
    """Check whether a solution is degenerate.

    A solution is degenerate when any Steiner point coincides with a terminal,
    two Steiner points coincide, or any edge has near-zero length.

    Args:
        terminals: Terminal points.
        steiner_points: Steiner point positions.
        edges: Edge list.
        tol: Distance threshold.

    Returns:
        ``True`` if the solution is degenerate.

    Example:
        >>> _is_degenerate([Point(0,0)], [Point(0,0)], [(0,1)])
        True
    """
    all_pts = terminals + steiner_points

    for sp in steiner_points:
        for t in terminals:
            if distance(sp, t) < tol:
                return True

    for i in range(len(steiner_points)):
        for j in range(i + 1, len(steiner_points)):
            if distance(steiner_points[i], steiner_points[j]) < tol:
                return True

    for a, b in edges:
        if distance(all_pts[a], all_pts[b]) < tol:
            return True

    return False


def _verify_angles(
    terminals: list[Point],
    steiner_points: list[Point],
    edges: list[tuple[int, int]],
    steiner_indices: list[int],
    tol_degrees: float = 5.0,
) -> bool:
    """Verify that all Steiner-point angles are close to 120 degrees.

    Degenerate Steiner points (coinciding with another point) are skipped.

    Args:
        terminals: Terminal points.
        steiner_points: Steiner point positions.
        edges: Edge list.
        steiner_indices: Global indices of Steiner points.
        tol_degrees: Maximum allowed deviation from 120 degrees.

    Returns:
        ``True`` if every non-degenerate Steiner point has all angles
        within ``120 +/- tol_degrees``.

    Example:
        >>> _verify_angles(terms, steiners, edges, [3], tol_degrees=5.0)
        True
    """
    all_pts = terminals + steiner_points

    for s_idx in steiner_indices:
        sp = all_pts[s_idx]
        degen = False
        for k, p in enumerate(all_pts):
            if k != s_idx and distance(sp, p) < 1e-6:
                degen = True
                break
        if degen:
            continue

        angles = angles_at_node(all_pts, edges, s_idx)
        for ang in angles:
            if abs(ang - 120.0) > tol_degrees:
                return False

    return True


def optimize_topology(
    terminals: list[Point],
    topology: SteinerTopology,
    n_restarts: int = 10,
    seed: int | None = None,
) -> SteinerTree | None:
    """Find optimal Steiner point positions for a given topology.

    Two-phase approach per restart:
    1. Weiszfeld iteration (fast approximate).
    2. L-BFGS-B refinement via scipy (precise).

    The best result across all restarts is returned.

    Args:
        terminals: Terminal (city) coordinates.
        topology: A ``SteinerTopology`` describing the tree structure.
        n_restarts: Number of random restarts for multi-start optimisation.
        seed: RNG seed for reproducibility (``None`` for non-deterministic).

    Returns:
        A ``SteinerTree`` with optimised Steiner point positions, or ``None``
        if optimisation failed entirely.

    Raises:
        ValueError: If the topology doesn't match the terminal count.

    Example:
        >>> from steiner.topology import generate_full_topologies
        >>> ts = [Point(0,0), Point(1,0), Point(0.5,0.866)]
        >>> result = optimize_topology(ts, generate_full_topologies(3)[0])
        >>> round(result.total_length, 4)
        1.7321
    """
    if topology.n_terminals != len(terminals):
        raise ValueError(
            f"Topology expects {topology.n_terminals} terminals, "
            f"got {len(terminals)}"
        )

    n = len(terminals)
    s = topology.n_steiner_points

    # Special case: no Steiner points (e.g. n=2)
    if s == 0:
        length = total_tree_length(list(terminals), topology.edges)
        return SteinerTree(
            terminals=list(terminals),
            steiner_points=[],
            edges=topology.edges,
            total_length=length,
        )

    steiner_indices = list(range(n, n + s))
    rng = np.random.default_rng(seed)
    start_points_list = _generate_start_points(terminals, s, n_restarts, rng)

    best_result: list[Point] | None = None
    best_length = float("inf")

    for i, start_pts in enumerate(start_points_list):
        # Phase 1: Weiszfeld
        all_points = list(terminals) + start_pts
        weiszfeld_result = _weiszfeld_iteration(
            all_points, topology.edges, steiner_indices
        )

        # Phase 2: L-BFGS-B
        optimized_steiner, length = _scipy_optimize(
            terminals, weiszfeld_result, topology.edges, steiner_indices
        )

        logger.debug(
            "Topology edges=%s: restart %d/%d, length=%.6f",
            topology.edges,
            i + 1,
            n_restarts,
            length,
        )

        if math.isfinite(length) and length < best_length:
            best_length = length
            best_result = optimized_steiner

    if best_result is None:
        return None

    if _is_degenerate(terminals, best_result, topology.edges):
        logger.warning("Degenerate solution detected (length=%.6f)", best_length)

    logger.info("Best length for topology: %.6f", best_length)

    return SteinerTree(
        terminals=list(terminals),
        steiner_points=best_result,
        edges=topology.edges,
        total_length=best_length,
    )
