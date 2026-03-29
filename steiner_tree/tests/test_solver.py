import math
import time

import numpy as np
import pytest

from steiner.solver import (
    SolverResult,
    compare_methods,
    solve_steiner_tree,
    solve_steiner_tree_sequential,
)

S3 = math.sqrt(3)


# ---------------------------------------------------------------------------
# Known geometry solutions
# ---------------------------------------------------------------------------


class TestKnownGeometries:
    def test_solve_equilateral_triangle(self):
        cities = [(0, 0), (1, 0), (0.5, S3 / 2)]
        result = solve_steiner_tree(cities, n_restarts=5, max_workers=1, seed=42)

        assert result.steiner_length == pytest.approx(S3, abs=0.01)
        assert result.mst_length == pytest.approx(2.0, abs=0.01)
        assert result.savings_percent == pytest.approx(13.4, abs=1.0)
        assert result.n_cities == 3
        assert len(result.best_tree.steiner_points) == 1
        assert result.is_steiner_better_than_mst is True

    def test_solve_unit_square(self):
        cities = [(0, 0), (1, 0), (1, 1), (0, 1)]
        result = solve_steiner_tree(cities, n_restarts=5, max_workers=1, seed=42)

        assert result.steiner_length == pytest.approx(1 + S3, abs=0.01)
        assert result.mst_length == pytest.approx(3.0, abs=0.01)
        assert result.savings_percent == pytest.approx(8.9, abs=1.0)
        assert result.n_topologies_checked == 3
        assert len(result.best_tree.steiner_points) == 2

    def test_solve_two_cities(self):
        cities = [(0, 0), (3, 4)]
        result = solve_steiner_tree(cities, max_workers=1, seed=42)

        assert result.steiner_length == pytest.approx(5.0, abs=0.001)
        assert result.mst_length == pytest.approx(5.0, abs=0.001)
        assert result.savings_percent == pytest.approx(0.0, abs=0.1)
        assert result.is_steiner_better_than_mst is False
        assert len(result.best_tree.steiner_points) == 0

    def test_solve_collinear(self):
        cities = [(0, 0), (1, 0), (3, 0)]
        result = solve_steiner_tree(cities, n_restarts=5, max_workers=1, seed=42)

        assert result.steiner_length == pytest.approx(3.0, abs=0.05)
        assert result.mst_length == pytest.approx(3.0, abs=0.01)
        assert result.savings_percent < 1.0

    def test_solve_regular_pentagon(self):
        cities = [
            (math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5))
            for k in range(5)
        ]
        result = solve_steiner_tree(cities, n_restarts=3, max_workers=1, seed=42)

        assert result.steiner_length < result.mst_length
        assert result.savings_percent > 2.0
        assert len(result.best_tree.steiner_points) == 3
        assert result.n_topologies_checked == 15

    def test_solve_regular_hexagon(self):
        cities = [
            (math.cos(2 * math.pi * k / 6), math.sin(2 * math.pi * k / 6))
            for k in range(6)
        ]
        result = solve_steiner_tree(cities, n_restarts=5, max_workers=1, seed=42)

        # Regular hexagon Steiner tree should be <= MST
        assert result.steiner_length <= result.mst_length + 0.01
        assert result.n_topologies_checked == 105


# ---------------------------------------------------------------------------
# SolverResult
# ---------------------------------------------------------------------------


class TestSolverResult:
    def test_solver_result_summary(self):
        cities = [(0, 0), (1, 0), (1, 1), (0, 1)]
        result = solve_steiner_tree(cities, max_workers=1, seed=42)
        summary = result.summary()

        assert "Steiner length" in summary
        assert "MST length" in summary
        assert "Savings" in summary
        assert "Cities: 4" in summary

    def test_solver_result_top_k(self):
        cities = [(0, 0), (1, 0), (1, 1), (0, 1)]
        result = solve_steiner_tree(cities, max_workers=1, seed=42)

        assert 1 <= len(result.top_k_trees) <= 3
        assert result.top_k_trees[0].total_length == pytest.approx(
            result.steiner_length, abs=1e-6
        )
        for i in range(len(result.top_k_trees) - 1):
            assert (
                result.top_k_trees[i].total_length
                <= result.top_k_trees[i + 1].total_length + 1e-6
            )

    def test_solver_result_elapsed(self):
        cities = [(0, 0), (1, 0), (0.5, S3 / 2)]
        result = solve_steiner_tree(cities, max_workers=1, seed=42)

        assert result.elapsed_seconds > 0
        assert result.elapsed_seconds < 30


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_solve_too_few_cities(self):
        with pytest.raises(ValueError, match="at least 2"):
            solve_steiner_tree([(0, 0)])

    def test_solve_too_many_cities(self):
        cities = [(i, 0) for i in range(8)]
        with pytest.raises(ValueError, match="Maximum 7"):
            solve_steiner_tree(cities)

    def test_solve_empty(self):
        with pytest.raises(ValueError):
            solve_steiner_tree([])


# ---------------------------------------------------------------------------
# Steiner ratio bound
# ---------------------------------------------------------------------------


class TestSteinerRatio:
    @pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
    def test_steiner_ratio_bound(self, seed):
        rng = np.random.default_rng(seed)
        cities = [(float(rng.uniform(0, 10)), float(rng.uniform(0, 10))) for _ in range(5)]
        result = solve_steiner_tree(cities, n_restarts=3, max_workers=1, seed=seed)

        ratio = result.steiner_length / result.mst_length
        assert ratio >= S3 / 2 - 0.01
        assert ratio <= 1.0 + 0.01


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_solve_deterministic(self):
        cities = [(0, 0), (1, 0), (1, 1), (0, 1)]
        r1 = solve_steiner_tree(cities, n_restarts=5, max_workers=1, seed=42)
        r2 = solve_steiner_tree(cities, n_restarts=5, max_workers=1, seed=42)

        assert r1.steiner_length == pytest.approx(r2.steiner_length, abs=1e-10)
        assert r1.best_topology_index == r2.best_topology_index


# ---------------------------------------------------------------------------
# Multiprocessing
# ---------------------------------------------------------------------------


class TestParallel:
    def test_solve_parallel_same_as_sequential(self):
        cities = [(0, 0), (1, 0), (1, 1), (0, 1)]
        r_seq = solve_steiner_tree(cities, n_restarts=3, max_workers=1, seed=42)
        r_par = solve_steiner_tree(cities, n_restarts=3, max_workers=2, seed=42)

        assert r_seq.steiner_length == pytest.approx(r_par.steiner_length, abs=0.01)


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------


class TestPerformance:
    def test_solve_n6_performance(self):
        rng = np.random.default_rng(42)
        cities = [(float(rng.uniform(0, 10)), float(rng.uniform(0, 10))) for _ in range(6)]

        start = time.time()
        result = solve_steiner_tree(cities, n_restarts=3, max_workers=1, seed=42)
        elapsed = time.time() - start

        assert result.n_topologies_checked == 105
        assert elapsed < 15, f"n=6 took {elapsed:.1f}s, expected < 15s"

    @pytest.mark.slow
    def test_solve_n7_performance(self):
        rng = np.random.default_rng(42)
        cities = [(float(rng.uniform(0, 10)), float(rng.uniform(0, 10))) for _ in range(7)]

        start = time.time()
        result = solve_steiner_tree(cities, n_restarts=2, max_workers=1, seed=42)
        elapsed = time.time() - start

        assert result.steiner_length < result.mst_length + 0.01
        assert result.n_topologies_checked == 945
        assert elapsed < 60, f"n=7 took {elapsed:.1f}s, expected < 60s"


# ---------------------------------------------------------------------------
# compare_methods
# ---------------------------------------------------------------------------


class TestCompareMethods:
    def test_compare_methods_square(self):
        cities = [(0, 0), (1, 0), (1, 1), (0, 1)]
        comp = compare_methods(cities, seed=42)

        assert "steiner" in comp
        assert "mst" in comp
        assert "star" in comp
        assert "nn_tour" in comp

        assert comp["steiner"] <= comp["mst"]
        assert comp["steiner"] <= comp["star"]
        assert comp["steiner"] == pytest.approx(1 + S3, abs=0.01)
        assert comp["mst"] == pytest.approx(3.0, abs=0.01)

    def test_compare_methods_ordering(self):
        cities = [(0, 0), (1, 0), (0.5, S3 / 2)]
        comp = compare_methods(cities, seed=42)

        assert comp["steiner"] <= comp["mst"] + 0.01


# ---------------------------------------------------------------------------
# Callback
# ---------------------------------------------------------------------------


class TestCallback:
    def test_solve_with_callback(self):
        cities = [(0, 0), (1, 0), (1, 1), (0, 1)]
        callback_log: list[dict] = []

        def my_callback(topo_idx, total, current_best, this_length):
            callback_log.append(
                {"idx": topo_idx, "total": total, "best": current_best, "this": this_length}
            )

        solve_steiner_tree(cities, max_workers=1, seed=42, callback=my_callback)

        assert len(callback_log) == 3
        for entry in callback_log:
            assert entry["total"] == 3


# ---------------------------------------------------------------------------
# best_tree integrity
# ---------------------------------------------------------------------------


class TestIntegrity:
    def test_best_tree_integrity(self):
        cities = [(0, 0), (1, 0), (1, 1), (0, 1)]
        result = solve_steiner_tree(cities, max_workers=1, seed=42)
        tree = result.best_tree

        assert tree.verify_total_length(tol=1e-4)
        assert len(tree.terminals) == 4
        assert len(tree.all_points) == 4 + len(tree.steiner_points)
        assert len(tree.edges) == len(tree.all_points) - 1


# ---------------------------------------------------------------------------
# Sequential wrapper
# ---------------------------------------------------------------------------


class TestSequentialWrapper:
    def test_sequential_matches(self):
        cities = [(0, 0), (1, 0), (0.5, S3 / 2)]
        r1 = solve_steiner_tree(cities, n_restarts=5, max_workers=1, seed=42)
        r2 = solve_steiner_tree_sequential(cities, n_restarts=5, seed=42)

        assert r1.steiner_length == pytest.approx(r2.steiner_length, abs=1e-10)
