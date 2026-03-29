from __future__ import annotations

import math

import numpy as np

from steiner.types import Point


def distance(p1: Point, p2: Point) -> float:
    """Euclidean distance between two points.

    Args:
        p1: First point.
        p2: Second point.

    Returns:
        Euclidean distance.

    Example:
        >>> distance(Point(0, 0), Point(3, 4))
        5.0
    """
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def total_tree_length(all_points: list[Point], edges: list[tuple[int, int]]) -> float:
    """Sum of edge lengths in a tree.

    Args:
        all_points: All points (terminals + Steiner) in index order.
        edges: List of (i, j) index pairs.

    Returns:
        Total length of all edges.

    Example:
        >>> total_tree_length([Point(0,0), Point(1,0)], [(0,1)])
        1.0
    """
    return sum(distance(all_points[a], all_points[b]) for a, b in edges)


def angle_between(center: Point, p1: Point, p2: Point) -> float:
    """Angle at *center* between rays center->p1 and center->p2.

    Args:
        center: Vertex of the angle.
        p1: End of the first ray.
        p2: End of the second ray.

    Returns:
        Angle in degrees, in range (0, 180].

    Example:
        >>> angle_between(Point(0,0), Point(1,0), Point(0,1))
        90.0
    """
    dx1, dy1 = p1.x - center.x, p1.y - center.y
    dx2, dy2 = p2.x - center.x, p2.y - center.y

    if (dx1 == 0 and dy1 == 0) or (dx2 == 0 and dy2 == 0):
        return 0.0

    a1 = math.atan2(dy1, dx1)
    a2 = math.atan2(dy2, dx2)

    diff = abs(a1 - a2)
    if diff > math.pi:
        diff = 2 * math.pi - diff

    return math.degrees(diff)


def angles_at_node(
    all_points: list[Point],
    edges: list[tuple[int, int]],
    node_idx: int,
) -> list[float]:
    """Sorted list of sector angles between consecutive edges at a node.

    For a degree-3 Steiner point the result is three angles summing to 360.

    Args:
        all_points: All points in index order.
        edges: Edge list.
        node_idx: Index of the node to inspect.

    Returns:
        Angles in degrees, sorted ascending.

    Example:
        >>> # equilateral triangle Steiner point -> [120, 120, 120]
    """
    center = all_points[node_idx]

    # Collect polar angles to each neighbor
    polar: list[float] = []
    for a, b in edges:
        if a == node_idx:
            nb = all_points[b]
        elif b == node_idx:
            nb = all_points[a]
        else:
            continue
        polar.append(math.atan2(nb.y - center.y, nb.x - center.x))

    polar.sort()
    n = len(polar)
    if n < 2:
        return []

    diffs = [polar[i + 1] - polar[i] for i in range(n - 1)]
    diffs.append(2 * math.pi + polar[0] - polar[-1])

    return sorted(math.degrees(d) for d in diffs)


def fermat_point(a: Point, b: Point, c: Point) -> Point:
    """Fermat (Torricelli) point of triangle ABC.

    Minimises the sum of distances to the three vertices.  If any angle
    is >= 120 the Fermat point coincides with that vertex.

    Args:
        a: First vertex.
        b: Second vertex.
        c: Third vertex.

    Returns:
        The Fermat point as a Point.

    Example:
        >>> fermat_point(Point(0,0), Point(1,0), Point(0.5, 0.866))
        Point(x=0.5, y=0.2887...)
    """
    # Check for obtuse (>= 120) angle
    for vertex, o1, o2 in [(a, b, c), (b, a, c), (c, a, b)]:
        if angle_between(vertex, o1, o2) >= 120.0 - 1e-9:
            return Point(vertex.x, vertex.y)

    # Weiszfeld iterative method starting from centroid
    x, y = (a.x + b.x + c.x) / 3, (a.y + b.y + c.y) / 3
    vertices = [a, b, c]

    for _ in range(1000):
        wx, wy, w_sum = 0.0, 0.0, 0.0
        for v in vertices:
            d = math.hypot(x - v.x, y - v.y)
            if d < 1e-10:
                return Point(v.x, v.y)
            inv_d = 1.0 / d
            wx += v.x * inv_d
            wy += v.y * inv_d
            w_sum += inv_d
        nx, ny = wx / w_sum, wy / w_sum
        if max(abs(nx - x), abs(ny - y)) < 1e-10:
            x, y = nx, ny
            break
        x, y = nx, ny

    return Point(x, y)


def centroid(points: list[Point]) -> Point:
    """Arithmetic mean of a list of points.

    Args:
        points: Non-empty list of points.

    Returns:
        Centroid as a Point.

    Example:
        >>> centroid([Point(0,0), Point(3,0), Point(0,3)])
        Point(x=1.0, y=1.0)
    """
    n = len(points)
    return Point(sum(p.x for p in points) / n, sum(p.y for p in points) / n)


def triangle_area(a: Point, b: Point, c: Point) -> float:
    """Area of triangle ABC via the cross-product formula.

    Args:
        a: First vertex.
        b: Second vertex.
        c: Third vertex.

    Returns:
        Non-negative area.

    Example:
        >>> triangle_area(Point(0,0), Point(1,0), Point(0,1))
        0.5
    """
    return 0.5 * abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y))


def are_collinear(a: Point, b: Point, c: Point, tol: float = 1e-8) -> bool:
    """Check whether three points are collinear.

    Args:
        a, b, c: The three points.
        tol: Area threshold.

    Returns:
        True if the triangle area is below *tol*.

    Example:
        >>> are_collinear(Point(0,0), Point(1,1), Point(2,2))
        True
    """
    return triangle_area(a, b, c) < tol


def gradient_total_length(
    all_points: list[Point],
    edges: list[tuple[int, int]],
    steiner_indices: list[int],
) -> np.ndarray:
    """Analytic gradient of total tree length w.r.t. Steiner point coordinates.

    Args:
        all_points: All points (terminals + Steiner).
        edges: Edge list.
        steiner_indices: Global indices of Steiner points in *all_points*.

    Returns:
        1-D numpy array of shape ``(2 * len(steiner_indices),)`` laid out as
        ``[dx_s0, dy_s0, dx_s1, dy_s1, ...]``.

    Example:
        >>> grad = gradient_total_length(pts, edges, [3])
        >>> grad.shape
        (2,)
    """
    eps = 1e-12
    grad = np.zeros(2 * len(steiner_indices))
    idx_map = {si: k for k, si in enumerate(steiner_indices)}

    for a, b in edges:
        pa, pb = all_points[a], all_points[b]
        dx, dy = pa.x - pb.x, pa.y - pb.y
        d = max(math.hypot(dx, dy), eps)

        if a in idx_map:
            k = idx_map[a]
            grad[2 * k] += dx / d
            grad[2 * k + 1] += dy / d
        if b in idx_map:
            k = idx_map[b]
            grad[2 * k] -= dx / d
            grad[2 * k + 1] -= dy / d

    return grad


def minimum_spanning_tree(
    points: list[Point],
) -> tuple[list[tuple[int, int]], float]:
    """Minimum spanning tree (Kruskal's algorithm) for a set of points.

    Args:
        points: List of points.

    Returns:
        ``(edges, total_length)`` where *edges* is a list of ``(i, j)``
        index pairs and *total_length* is the sum of edge lengths.

    Example:
        >>> edges, length = minimum_spanning_tree([Point(0,0), Point(1,0)])
        >>> length
        1.0
    """
    n = len(points)
    if n <= 1:
        return [], 0.0

    # All pairwise edges sorted by distance
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            candidates.append((distance(points[i], points[j]), i, j))
    candidates.sort()

    # Union-Find
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> bool:
        rx, ry = find(x), find(y)
        if rx == ry:
            return False
        if rank[rx] < rank[ry]:
            rx, ry = ry, rx
        parent[ry] = rx
        if rank[rx] == rank[ry]:
            rank[rx] += 1
        return True

    mst_edges: list[tuple[int, int]] = []
    total = 0.0
    for d, i, j in candidates:
        if union(i, j):
            mst_edges.append((i, j))
            total += d
            if len(mst_edges) == n - 1:
                break

    return mst_edges, total
