import math
import time

import pytest

from steiner.types import Point
from steiner.geometry import (
    angles_at_node,
    centroid,
    distance,
    minimum_spanning_tree,
    total_tree_length,
)
from steiner.topology import generate_full_topologies
from steiner.optimizer import (
    _is_degenerate,
    _scipy_optimize,
    _verify_angles,
    _weiszfeld_iteration,
    optimize_topology,
)

S3 = math.sqrt(3)


# ---------------------------------------------------------------------------
# Known-solution tests (most important)
# ---------------------------------------------------------------------------


class TestKnownSolutions:
    def test_optimize_equilateral_triangle(self):
        """3-city equilateral triangle: length = sqrt(3)."""
        terminals = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        topos = generate_full_topologies(3)
        result = optimize_topology(terminals, topos[0], n_restarts=5, seed=42)

        assert result is not None
        assert result.total_length == pytest.approx(S3, abs=0.01)
        assert len(result.steiner_points) == 1
        assert result.steiner_points[0].almost_equal(
            Point(0.5, S3 / 6), tol=0.01
        )

    def test_optimize_unit_square(self):
        """4-city unit square: best length = 1 + sqrt(3)."""
        terminals = [Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)]
        topos = generate_full_topologies(4)

        best = None
        for topo in topos:
            result = optimize_topology(terminals, topo, n_restarts=5, seed=42)
            if result and (best is None or result.total_length < best.total_length):
                best = result

        assert best is not None
        assert best.total_length == pytest.approx(1 + S3, abs=0.01)
        assert len(best.steiner_points) == 2

    def test_optimize_two_cities(self):
        """2 cities — no Steiner points, length = distance."""
        terminals = [Point(0, 0), Point(3, 4)]
        topos = generate_full_topologies(2)
        result = optimize_topology(terminals, topos[0], seed=42)

        assert result is not None
        assert result.total_length == pytest.approx(5.0, abs=0.001)
        assert len(result.steiner_points) == 0

    def test_optimize_collinear_three(self):
        """3 collinear cities: degenerate, length ~ MST = 3.0."""
        terminals = [Point(0, 0), Point(1, 0), Point(3, 0)]
        topos = generate_full_topologies(3)
        result = optimize_topology(terminals, topos[0], n_restarts=5, seed=42)

        assert result is not None
        assert result.total_length == pytest.approx(3.0, abs=0.05)

    def test_optimize_obtuse_triangle(self):
        """Obtuse triangle: result <= MST."""
        terminals = [Point(0, 0), Point(10, 0), Point(5, 0.5)]
        topos = generate_full_topologies(3)
        result = optimize_topology(terminals, topos[0], n_restarts=5, seed=42)
        _, mst_length = minimum_spanning_tree(terminals)

        assert result is not None
        assert result.total_length <= mst_length + 0.01


# ---------------------------------------------------------------------------
# Angle verification
# ---------------------------------------------------------------------------


class TestAngles:
    def test_angles_120_equilateral(self):
        terminals = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        topos = generate_full_topologies(3)
        result = optimize_topology(terminals, topos[0], n_restarts=5, seed=42)

        assert result is not None
        angles = angles_at_node(result.all_points, result.edges, 3)
        for a in angles:
            assert a == pytest.approx(120.0, abs=2.0)

    def test_angles_120_square(self):
        terminals = [Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)]
        topos = generate_full_topologies(4)

        best = None
        for topo in topos:
            result = optimize_topology(terminals, topo, n_restarts=5, seed=42)
            if result and (best is None or result.total_length < best.total_length):
                best = result

        assert best is not None
        n = len(terminals)
        for s_idx in range(n, n + len(best.steiner_points)):
            angles = angles_at_node(best.all_points, best.edges, s_idx)
            for a in angles:
                assert a == pytest.approx(120.0, abs=2.0)


# ---------------------------------------------------------------------------
# Weiszfeld isolation
# ---------------------------------------------------------------------------


class TestWeiszfeld:
    def test_weiszfeld_converges_equilateral(self):
        terminals = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        start = [centroid(terminals)]
        all_pts = terminals + start
        result = _weiszfeld_iteration(all_pts, [(0, 3), (1, 3), (2, 3)], [3])

        assert result[0].almost_equal(Point(0.5, S3 / 6), tol=0.01)

    def test_weiszfeld_does_not_modify_input(self):
        terminals = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        start = [Point(0.5, 0.5)]
        all_pts = terminals + start
        original = [Point(p.x, p.y) for p in all_pts]

        _weiszfeld_iteration(all_pts, [(0, 3), (1, 3), (2, 3)], [3])

        for orig, curr in zip(original, all_pts):
            assert orig.almost_equal(curr), "Weiszfeld modified input list!"


# ---------------------------------------------------------------------------
# Scipy isolation
# ---------------------------------------------------------------------------


class TestScipy:
    def test_scipy_improves_on_start(self):
        terminals = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        bad_start = [Point(0.5, 0.5)]
        edges = [(0, 3), (1, 3), (2, 3)]
        steiner_indices = [3]

        start_length = total_tree_length(terminals + bad_start, edges)
        _, opt_length = _scipy_optimize(terminals, bad_start, edges, steiner_indices)

        assert opt_length <= start_length + 1e-6
        assert opt_length == pytest.approx(S3, abs=0.01)


# ---------------------------------------------------------------------------
# Degeneracy detection
# ---------------------------------------------------------------------------


class TestDegenerate:
    def test_is_degenerate_overlap_with_terminal(self):
        terminals = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        steiner = [Point(0, 0)]
        assert _is_degenerate(terminals, steiner, [(0, 3), (1, 3), (2, 3)]) is True

    def test_is_degenerate_normal(self):
        terminals = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        steiner = [Point(0.5, 0.2887)]
        assert _is_degenerate(terminals, steiner, [(0, 3), (1, 3), (2, 3)]) is False

    def test_is_degenerate_steiner_overlap(self):
        terminals = [Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)]
        steiner = [Point(0.5, 0.3), Point(0.5, 0.3)]
        edges = [(0, 4), (1, 4), (4, 5), (2, 5), (3, 5)]
        assert _is_degenerate(terminals, steiner, edges) is True


# ---------------------------------------------------------------------------
# Determinism & multi-start
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_deterministic_with_seed(self):
        terminals = [Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)]
        topos = generate_full_topologies(4)

        r1 = optimize_topology(terminals, topos[0], n_restarts=5, seed=42)
        r2 = optimize_topology(terminals, topos[0], n_restarts=5, seed=42)

        assert r1 is not None and r2 is not None
        assert r1.total_length == pytest.approx(r2.total_length, abs=1e-10)

    def test_more_restarts_not_worse(self):
        terminals = [Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)]
        topos = generate_full_topologies(4)

        r_few = optimize_topology(terminals, topos[0], n_restarts=2, seed=42)
        r_many = optimize_topology(terminals, topos[0], n_restarts=15, seed=42)

        assert r_few is not None and r_many is not None
        assert r_many.total_length <= r_few.total_length + 1e-6


# ---------------------------------------------------------------------------
# Pentagon (n=5)
# ---------------------------------------------------------------------------


class TestPentagon:
    def test_optimize_regular_pentagon(self):
        terminals = [
            Point(math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5))
            for k in range(5)
        ]
        topos = generate_full_topologies(5)
        _, mst_length = minimum_spanning_tree(terminals)

        best = None
        for topo in topos:
            result = optimize_topology(terminals, topo, n_restarts=3, seed=42)
            if result and (best is None or result.total_length < best.total_length):
                best = result

        assert best is not None
        assert best.total_length < mst_length
        assert len(best.steiner_points) == 3
        savings = (mst_length - best.total_length) / mst_length
        assert savings > 0.02  # at least 2% shorter than MST


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------


class TestPerformance:
    def test_optimize_single_topology_speed(self):
        terminals = [
            Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1), Point(0.5, 1.5)
        ]
        topos = generate_full_topologies(5)

        start = time.time()
        result = optimize_topology(terminals, topos[0], n_restarts=5, seed=42)
        elapsed = time.time() - start

        assert result is not None
        assert elapsed < 2.0, f"Too slow: {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# Consistency with types.py
# ---------------------------------------------------------------------------


class TestConsistency:
    def test_result_verify_total_length(self):
        terminals = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        topos = generate_full_topologies(3)
        result = optimize_topology(terminals, topos[0], n_restarts=5, seed=42)

        assert result is not None
        assert result.verify_total_length(tol=1e-4)
