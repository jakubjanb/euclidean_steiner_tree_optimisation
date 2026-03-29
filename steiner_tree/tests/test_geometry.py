import math

import numpy as np
import pytest

from steiner.types import Point
from steiner.geometry import (
    distance,
    total_tree_length,
    angle_between,
    angles_at_node,
    fermat_point,
    centroid,
    triangle_area,
    are_collinear,
    gradient_total_length,
    minimum_spanning_tree,
)

S3 = math.sqrt(3)


# ---------------------------------------------------------------------------
# distance
# ---------------------------------------------------------------------------


class TestDistance:
    def test_distance_3_4_5(self):
        assert distance(Point(0, 0), Point(3, 4)) == pytest.approx(5.0)

    def test_distance_zero(self):
        assert distance(Point(1, 1), Point(1, 1)) == pytest.approx(0.0)

    def test_distance_symmetric(self):
        a, b = Point(1, 2), Point(4, 6)
        assert distance(a, b) == pytest.approx(distance(b, a))

    def test_distance_unit(self):
        assert distance(Point(0, 0), Point(1, 0)) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# total_tree_length
# ---------------------------------------------------------------------------


class TestTotalTreeLength:
    def test_total_length_square_perimeter(self):
        pts = [Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        assert total_tree_length(pts, edges) == pytest.approx(4.0)

    def test_total_length_single_edge(self):
        pts = [Point(0, 0), Point(3, 4)]
        assert total_tree_length(pts, [(0, 1)]) == pytest.approx(5.0)

    def test_total_length_triangle(self):
        pts = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        edges = [(0, 1), (1, 2), (2, 0)]
        assert total_tree_length(pts, edges) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# angle_between
# ---------------------------------------------------------------------------


class TestAngleBetween:
    def test_angle_right(self):
        assert angle_between(Point(0, 0), Point(1, 0), Point(0, 1)) == pytest.approx(
            90.0, abs=1e-6
        )

    def test_angle_straight(self):
        assert angle_between(
            Point(0, 0), Point(1, 0), Point(-1, 0)
        ) == pytest.approx(180.0, abs=1e-6)

    def test_angle_acute_60(self):
        # Equilateral triangle: angle at (0,0) between (1,0) and (0.5, sqrt3/2)
        assert angle_between(
            Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)
        ) == pytest.approx(60.0, abs=1e-6)

    def test_angle_symmetric(self):
        c, p1, p2 = Point(0, 0), Point(1, 2), Point(-1, 3)
        assert angle_between(c, p1, p2) == pytest.approx(angle_between(c, p2, p1))

    def test_angle_120(self):
        assert angle_between(
            Point(0, 0), Point(1, 0), Point(-0.5, S3 / 2)
        ) == pytest.approx(120.0, abs=1e-6)


# ---------------------------------------------------------------------------
# angles_at_node
# ---------------------------------------------------------------------------


class TestAnglesAtNode:
    def test_angles_steiner_equilateral(self):
        pts = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2), Point(0.5, S3 / 6)]
        edges = [(0, 3), (1, 3), (2, 3)]
        angles = angles_at_node(pts, edges, 3)
        assert len(angles) == 3
        for a in angles:
            assert a == pytest.approx(120.0, abs=1.0)
        assert sum(angles) == pytest.approx(360.0, abs=1e-6)

    def test_angles_degree_2_node(self):
        pts = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        edges = [(0, 1), (0, 2)]
        angles = angles_at_node(pts, edges, 0)
        assert len(angles) == 2
        assert angles[0] == pytest.approx(60.0, abs=1e-6)
        assert angles[1] == pytest.approx(300.0, abs=1e-6)


# ---------------------------------------------------------------------------
# fermat_point
# ---------------------------------------------------------------------------


class TestFermatPoint:
    def test_fermat_equilateral(self):
        a, b, c = Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)
        fp = fermat_point(a, b, c)
        assert fp.x == pytest.approx(0.5, abs=1e-4)
        assert fp.y == pytest.approx(S3 / 6, abs=1e-4)
        # Sum of distances == sqrt(3)
        sd = distance(fp, a) + distance(fp, b) + distance(fp, c)
        assert sd == pytest.approx(S3, abs=1e-4)

    def test_fermat_obtuse_triangle(self):
        # Angle at C is >= 120°
        a, b, c = Point(0, 0), Point(10, 0), Point(5, 0.5)
        fp = fermat_point(a, b, c)
        # The vertex with the large angle is C
        assert fp.x == pytest.approx(c.x, abs=1e-6)
        assert fp.y == pytest.approx(c.y, abs=1e-6)

    def test_fermat_right_triangle(self):
        a, b, c = Point(0, 0), Point(1, 0), Point(0, 1)
        fp = fermat_point(a, b, c)
        sd_fermat = distance(fp, a) + distance(fp, b) + distance(fp, c)
        ctr = centroid([a, b, c])
        sd_centroid = distance(ctr, a) + distance(ctr, b) + distance(ctr, c)
        assert sd_fermat < sd_centroid + 1e-6

    def test_fermat_collinear(self):
        a, b, c = Point(0, 0), Point(1, 0), Point(2, 0)
        fp = fermat_point(a, b, c)
        # Middle point is optimal
        assert fp.x == pytest.approx(1.0, abs=1e-6)
        assert fp.y == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# centroid
# ---------------------------------------------------------------------------


class TestCentroid:
    def test_centroid_triangle(self):
        c = centroid([Point(0, 0), Point(3, 0), Point(0, 3)])
        assert c.x == pytest.approx(1.0) and c.y == pytest.approx(1.0)

    def test_centroid_single(self):
        c = centroid([Point(7, 3)])
        assert c.x == pytest.approx(7.0) and c.y == pytest.approx(3.0)

    def test_centroid_square(self):
        c = centroid([Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)])
        assert c.x == pytest.approx(0.5) and c.y == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# triangle_area
# ---------------------------------------------------------------------------


class TestTriangleArea:
    def test_area_unit_right(self):
        assert triangle_area(Point(0, 0), Point(1, 0), Point(0, 1)) == pytest.approx(
            0.5
        )

    def test_area_equilateral(self):
        assert triangle_area(
            Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)
        ) == pytest.approx(S3 / 4, abs=1e-6)

    def test_area_collinear(self):
        assert triangle_area(
            Point(0, 0), Point(1, 0), Point(2, 0)
        ) == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# are_collinear
# ---------------------------------------------------------------------------


class TestAreCollinear:
    def test_collinear_true(self):
        assert are_collinear(Point(0, 0), Point(1, 1), Point(2, 2))

    def test_collinear_false(self):
        assert not are_collinear(Point(0, 0), Point(1, 1), Point(2, 0))


# ---------------------------------------------------------------------------
# gradient_total_length
# ---------------------------------------------------------------------------


class TestGradientTotalLength:
    def test_gradient_shape(self):
        pts = [
            Point(0, 0),
            Point(1, 0),
            Point(1, 1),
            Point(0, 1),
            Point(0.5, S3 / 6),
            Point(0.5, 1 - S3 / 6),
        ]
        edges = [(0, 4), (1, 4), (4, 5), (2, 5), (3, 5)]
        grad = gradient_total_length(pts, edges, [4, 5])
        assert grad.shape == (4,)

    def test_gradient_numerical_check(self):
        pts = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2), Point(0.5, 0.2)]
        edges = [(0, 3), (1, 3), (2, 3)]
        steiner_idx = [3]

        analytic = gradient_total_length(pts, edges, steiner_idx)

        # Numerical gradient via central differences
        h = 1e-5
        numerical = np.zeros_like(analytic)
        for k, (attr_idx, attr) in enumerate([(0, "x"), (1, "y")]):
            pts_plus = [Point(p.x, p.y) for p in pts]
            pts_minus = [Point(p.x, p.y) for p in pts]
            if attr == "x":
                pts_plus[3] = Point(pts[3].x + h, pts[3].y)
                pts_minus[3] = Point(pts[3].x - h, pts[3].y)
            else:
                pts_plus[3] = Point(pts[3].x, pts[3].y + h)
                pts_minus[3] = Point(pts[3].x, pts[3].y - h)
            f_plus = total_tree_length(pts_plus, edges)
            f_minus = total_tree_length(pts_minus, edges)
            numerical[k] = (f_plus - f_minus) / (2 * h)

        np.testing.assert_allclose(analytic, numerical, atol=1e-4)

    def test_gradient_at_optimum(self):
        # At the Fermat point of an equilateral triangle, gradient ≈ 0
        pts = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2), Point(0.5, S3 / 6)]
        edges = [(0, 3), (1, 3), (2, 3)]
        grad = gradient_total_length(pts, edges, [3])
        assert np.linalg.norm(grad) < 0.01


# ---------------------------------------------------------------------------
# minimum_spanning_tree
# ---------------------------------------------------------------------------


class TestMinimumSpanningTree:
    def test_mst_square(self):
        pts = [Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)]
        edges, length = minimum_spanning_tree(pts)
        assert len(edges) == 3
        assert length == pytest.approx(3.0, abs=1e-6)

    def test_mst_triangle(self):
        pts = [Point(0, 0), Point(1, 0), Point(0.5, S3 / 2)]
        edges, length = minimum_spanning_tree(pts)
        assert len(edges) == 2
        assert length == pytest.approx(2.0, abs=1e-6)

    def test_mst_two_points(self):
        edges, length = minimum_spanning_tree([Point(0, 0), Point(5, 0)])
        assert len(edges) == 1
        assert length == pytest.approx(5.0)

    def test_mst_collinear(self):
        pts = [Point(0, 0), Point(1, 0), Point(3, 0)]
        edges, length = minimum_spanning_tree(pts)
        assert len(edges) == 2
        assert length == pytest.approx(3.0)

    def test_mst_vs_steiner_bound(self):
        pts = [Point(0, 0), Point(1, 0), Point(1, 1), Point(0, 1)]
        _, mst_length = minimum_spanning_tree(pts)
        steiner_length = 1 + S3
        assert mst_length >= steiner_length - 1e-6
