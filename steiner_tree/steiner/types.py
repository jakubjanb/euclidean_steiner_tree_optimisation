from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass
class Point:
    x: float
    y: float

    def distance_to(self, other: Point) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def __iter__(self):
        yield self.x
        yield self.y

    def almost_equal(self, other: Point, tol: float = 1e-8) -> bool:
        return abs(self.x - other.x) < tol and abs(self.y - other.y) < tol

    @classmethod
    def from_tuple(cls, t: tuple[float, float]) -> Point:
        return cls(t[0], t[1])

    def to_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class Edge:
    start: int
    end: int

    @property
    def sorted_pair(self) -> tuple[int, int]:
        return (min(self.start, self.end), max(self.start, self.end))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Edge):
            return NotImplemented
        return self.sorted_pair == other.sorted_pair

    def __hash__(self) -> int:
        return hash(self.sorted_pair)


@dataclass
class SteinerTopology:
    n_terminals: int
    n_steiner_points: int
    edges: list[tuple[int, int]]

    @property
    def n_total_points(self) -> int:
        return self.n_terminals + self.n_steiner_points

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def get_neighbors(self, node_idx: int) -> list[int]:
        neighbors = []
        for a, b in self.edges:
            if a == node_idx:
                neighbors.append(b)
            elif b == node_idx:
                neighbors.append(a)
        return neighbors

    def validate(self) -> bool:
        n = self.n_total_points

        # Tree must have exactly n - 1 edges
        if len(self.edges) != n - 1:
            return False

        # Build degree array
        degree = [0] * n
        adj: list[list[int]] = [[] for _ in range(n)]
        for a, b in self.edges:
            degree[a] += 1
            degree[b] += 1
            adj[a].append(b)
            adj[b].append(a)

        # Every terminal must have degree >= 1
        for i in range(self.n_terminals):
            if degree[i] < 1:
                return False

        # Every Steiner point must have degree exactly 3
        for i in range(self.n_terminals, n):
            if degree[i] != 3:
                return False

        # Graph must be connected (BFS)
        visited = set()
        queue = deque([0])
        visited.add(0)
        while queue:
            node = queue.popleft()
            for neighbor in adj[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return len(visited) == n


@dataclass
class SteinerTree:
    terminals: list[Point]
    steiner_points: list[Point]
    edges: list[tuple[int, int]]
    total_length: float

    @property
    def all_points(self) -> list[Point]:
        return self.terminals + self.steiner_points

    def edge_length(self, edge_idx: int) -> float:
        a, b = self.edges[edge_idx]
        points = self.all_points
        return points[a].distance_to(points[b])

    def edge_lengths(self) -> list[float]:
        return [self.edge_length(i) for i in range(len(self.edges))]

    def verify_total_length(self, tol: float = 1e-6) -> bool:
        return abs(self.total_length - sum(self.edge_lengths())) < tol

    def steiner_angles(self) -> dict[int, list[float]]:
        result = {}
        points = self.all_points
        for i in range(len(self.steiner_points)):
            global_idx = len(self.terminals) + i
            sp = points[global_idx]

            # Find neighbors of this Steiner point
            neighbors = []
            for a, b in self.edges:
                if a == global_idx:
                    neighbors.append(b)
                elif b == global_idx:
                    neighbors.append(a)

            # Compute angle from Steiner point to each neighbor
            angles = []
            for n_idx in neighbors:
                nb = points[n_idx]
                angle = math.atan2(nb.y - sp.y, nb.x - sp.x)
                angles.append(angle)

            # Sort angles, compute consecutive differences (with wrap-around)
            angles.sort()
            n = len(angles)
            diffs = []
            for j in range(n - 1):
                diffs.append(angles[j + 1] - angles[j])
            if n > 0:
                diffs.append(2 * math.pi + angles[0] - angles[-1])

            result[global_idx] = sorted(math.degrees(d) for d in diffs)

        return result
