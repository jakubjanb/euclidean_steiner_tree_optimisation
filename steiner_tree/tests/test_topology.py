import time

import pytest

from steiner.types import SteinerTopology
from steiner.topology import (
    generate_full_topologies,
    generate_all_topologies,
    expected_topology_count,
    topology_to_adjacency,
    _reindex_topology,
    _insert_on_edge,
)


# ---------------------------------------------------------------------------
# Topology count (most important correctness check)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, expected_count",
    [(2, 1), (3, 1), (4, 3), (5, 15), (6, 105), (7, 945)],
)
def test_topology_count(n, expected_count):
    assert len(generate_full_topologies(n)) == expected_count


# ---------------------------------------------------------------------------
# Structural validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_all_topologies_valid(n):
    """Every generated topology must pass validate()."""
    for i, topo in enumerate(generate_full_topologies(n)):
        assert topo.validate(), f"Topology {i} for n={n} failed validation"


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_topology_dimensions(n):
    for topo in generate_full_topologies(n):
        assert topo.n_terminals == n
        assert topo.n_steiner_points == n - 2
        assert topo.n_edges == 2 * n - 3


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_terminal_degrees(n):
    """Every terminal (0..n-1) must have degree exactly 1."""
    for topo in generate_full_topologies(n):
        for t in range(n):
            deg = len(topo.get_neighbors(t))
            assert deg == 1, (
                f"Terminal {t} has degree {deg}, expected 1. Edges: {topo.edges}"
            )


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_steiner_degrees(n):
    """Every Steiner point (n..2n-3) must have degree exactly 3."""
    for topo in generate_full_topologies(n):
        for s in range(n, 2 * n - 2):
            deg = len(topo.get_neighbors(s))
            assert deg == 3, (
                f"Steiner point {s} has degree {deg}, expected 3. Edges: {topo.edges}"
            )


# ---------------------------------------------------------------------------
# Uniqueness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_topologies_unique(n):
    """No two topologies may share the same edge set."""
    topologies = generate_full_topologies(n)
    edge_sets = [
        frozenset(tuple(sorted(e)) for e in topo.edges) for topo in topologies
    ]
    assert len(set(edge_sets)) == len(edge_sets), "Duplicate topologies found"


# ---------------------------------------------------------------------------
# Small-n concrete checks
# ---------------------------------------------------------------------------


def test_n2_direct_edge():
    topos = generate_full_topologies(2)
    assert len(topos) == 1
    topo = topos[0]
    assert topo.n_terminals == 2
    assert topo.n_steiner_points == 0
    assert set(tuple(sorted(e)) for e in topo.edges) == {(0, 1)}


def test_n3_single_topology():
    topos = generate_full_topologies(3)
    assert len(topos) == 1
    adj = topology_to_adjacency(topos[0])
    assert set(adj[3]) == {0, 1, 2}
    for t in [0, 1, 2]:
        assert adj[t] == [3]


def test_n4_three_topologies():
    topos = generate_full_topologies(4)
    assert len(topos) == 3

    # Every topology must contain the Steiner-Steiner edge (4,5)
    for topo in topos:
        edge_set = {tuple(sorted(e)) for e in topo.edges}
        assert (4, 5) in edge_set, f"Missing Steiner-Steiner edge. Edges: {topo.edges}"

    # Three distinct terminal partitions across the two Steiner nodes
    partitions = set()
    for topo in topos:
        adj = topology_to_adjacency(topo)
        group_a = frozenset(t for t in adj[4] if t < 4)
        group_b = frozenset(t for t in adj[5] if t < 4)
        partitions.add(frozenset([group_a, group_b]))
    assert len(partitions) == 3, "Expected 3 distinct partitions of terminals"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_n1_raises():
    with pytest.raises(ValueError):
        generate_full_topologies(1)
    with pytest.raises(ValueError):
        generate_full_topologies(0)


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------


def test_n7_performance():
    start = time.time()
    topos = generate_full_topologies(7)
    elapsed = time.time() - start
    assert len(topos) == 945
    assert elapsed < 2.0, f"Too slow: {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def test_expected_topology_count():
    assert expected_topology_count(2) == 1
    assert expected_topology_count(3) == 1
    assert expected_topology_count(4) == 3
    assert expected_topology_count(5) == 15
    assert expected_topology_count(6) == 105
    assert expected_topology_count(7) == 945


def test_reindex_topology():
    old = SteinerTopology(n_terminals=3, n_steiner_points=1, edges=[(0, 3), (1, 3), (2, 3)])
    new_edges = _reindex_topology(old, new_n_terminals=4)
    normalised = sorted(tuple(sorted(e)) for e in new_edges)
    expected = sorted([(0, 4), (1, 4), (2, 4)])
    assert normalised == expected


def test_insert_on_edge():
    edges = [(0, 4), (1, 4), (2, 4)]
    result = _insert_on_edge(edges, (1, 4), new_terminal_idx=3, new_steiner_idx=5)
    norm = sorted(tuple(sorted(e)) for e in result)
    expected = sorted([(0, 4), (2, 4), (1, 5), (4, 5), (3, 5)])
    assert norm == expected


def test_topology_to_adjacency():
    topo = SteinerTopology(n_terminals=3, n_steiner_points=1, edges=[(0, 3), (1, 3), (2, 3)])
    adj = topology_to_adjacency(topo)
    assert adj[3] == [0, 1, 2]
    assert adj[0] == [3]


# ---------------------------------------------------------------------------
# generate_all_topologies consistency
# ---------------------------------------------------------------------------


def test_generate_all_topologies_includes_full():
    for n in [3, 4, 5, 6]:
        full = generate_full_topologies(n)
        all_topos = generate_all_topologies(n)
        assert len(all_topos) >= len(full)
