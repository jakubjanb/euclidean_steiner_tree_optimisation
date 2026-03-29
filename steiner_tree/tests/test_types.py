import math

import pytest

from steiner.types import Edge, Point, SteinerTopology, SteinerTree


# ---------------------------------------------------------------------------
# Point
# ---------------------------------------------------------------------------


class TestPoint:
    def test_distance_to(self):
        assert Point(0.0, 0.0).distance_to(Point(3.0, 4.0)) == 5.0

    def test_distance_to_same(self):
        p = Point(3.0, 4.0)
        assert p.distance_to(p) == 0.0

    def test_iter(self):
        x, y = Point(3.0, 4.0)
        assert x == 3.0
        assert y == 4.0

    def test_almost_equal_true(self):
        assert Point(1.0, 2.0).almost_equal(Point(1.0 + 1e-10, 2.0))

    def test_almost_equal_false(self):
        assert not Point(1.0, 2.0).almost_equal(Point(1.1, 2.0))

    def test_from_tuple(self):
        p = Point.from_tuple((3.0, 4.0))
        assert p.x == 3.0 and p.y == 4.0

    def test_to_tuple(self):
        assert Point(3.0, 4.0).to_tuple() == (3.0, 4.0)

    def test_from_tuple_to_tuple_roundtrip(self):
        t = (3.14, 2.72)
        assert Point.from_tuple(t).to_tuple() == t


# ---------------------------------------------------------------------------
# Edge
# ---------------------------------------------------------------------------


class TestEdge:
    def test_edge_equality(self):
        assert Edge(0, 1) == Edge(1, 0)

    def test_edge_hash(self):
        assert len({Edge(0, 1), Edge(1, 0)}) == 1

    def test_sorted_pair(self):
        assert Edge(3, 1).sorted_pair == (1, 3)


# ---------------------------------------------------------------------------
# SteinerTopology
# ---------------------------------------------------------------------------


class TestSteinerTopology:
    def test_topology_3_cities(self):
        topo = SteinerTopology(
            n_terminals=3,
            n_steiner_points=1,
            edges=[(0, 3), (1, 3), (2, 3)],
        )
        assert topo.validate()
        assert topo.n_total_points == 4
        assert topo.n_edges == 3
        assert sorted(topo.get_neighbors(3)) == [0, 1, 2]

    def test_topology_4_cities_square(self):
        topo = SteinerTopology(
            n_terminals=4,
            n_steiner_points=2,
            edges=[(0, 4), (1, 4), (4, 5), (2, 5), (3, 5)],
        )
        assert topo.validate()

    def test_topology_invalid_degree(self):
        # Steiner point 2 has degree 2 instead of required 3
        topo = SteinerTopology(
            n_terminals=2,
            n_steiner_points=1,
            edges=[(0, 2), (1, 2)],
        )
        assert not topo.validate()

    def test_topology_invalid_disconnected(self):
        # Two separate stars — edge count correct, degrees correct, but disconnected
        topo = SteinerTopology(
            n_terminals=6,
            n_steiner_points=2,
            edges=[(0, 6), (1, 6), (2, 6), (0, 1), (3, 7), (4, 7), (5, 7)],
        )
        assert not topo.validate()

    def test_topology_invalid_edge_count(self):
        # 4 edges instead of required 3
        topo = SteinerTopology(
            n_terminals=3,
            n_steiner_points=1,
            edges=[(0, 3), (1, 3), (2, 3), (0, 1)],
        )
        assert not topo.validate()


# ---------------------------------------------------------------------------
# SteinerTree
# ---------------------------------------------------------------------------


class TestSteinerTree:
    def test_square_steiner_tree(self):
        s3 = math.sqrt(3)
        terminals = [Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)]
        steiner_pts = [Point(0.5, s3 / 6), Point(0.5, 1 - s3 / 6)]
        edges = [(0, 4), (1, 4), (4, 5), (2, 5), (3, 5)]
        total_length = 1 + s3

        tree = SteinerTree(
            terminals=terminals,
            steiner_points=steiner_pts,
            edges=edges,
            total_length=total_length,
        )
        assert tree.verify_total_length()
        assert len(tree.all_points) == 6

    def test_edge_lengths(self):
        tree = SteinerTree(
            terminals=[Point(0, 0), Point(3, 4)],
            steiner_points=[],
            edges=[(0, 1)],
            total_length=5.0,
        )
        lengths = tree.edge_lengths()
        assert len(lengths) == 1
        assert lengths[0] == pytest.approx(5.0)

    def test_steiner_angles_120(self):
        s3 = math.sqrt(3)
        terminals = [Point(0, 0), Point(1, 0), Point(0.5, s3 / 2)]
        steiner_pts = [Point(0.5, s3 / 6)]
        edges = [(0, 3), (1, 3), (2, 3)]
        total_length = s3  # 3 × (1/√3) = √3

        tree = SteinerTree(
            terminals=terminals,
            steiner_points=steiner_pts,
            edges=edges,
            total_length=total_length,
        )

        angles = tree.steiner_angles()
        assert 3 in angles
        assert len(angles[3]) == 3
        for angle in angles[3]:
            assert angle == pytest.approx(120.0, abs=1.0)

    def test_trivial_two_cities(self):
        tree = SteinerTree(
            terminals=[Point(0, 0), Point(1, 0)],
            steiner_points=[],
            edges=[(0, 1)],
            total_length=1.0,
        )
        assert tree.verify_total_length()
        assert len(tree.all_points) == 2
        assert len(tree.steiner_angles()) == 0
