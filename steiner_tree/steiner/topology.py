from __future__ import annotations

from steiner.types import SteinerTopology


def expected_topology_count(n: int) -> int:
    """Expected number of full Steiner topologies for *n* terminals.

    Uses the recurrence T(2)=1, T(n) = (2n-5) * T(n-1) for n >= 3.

    Args:
        n: Number of terminals (>= 2).

    Returns:
        Number of distinct full topologies.

    Example:
        >>> expected_topology_count(5)
        15
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if n == 2:
        return 1
    count = 1
    for k in range(3, n + 1):
        count *= 2 * k - 5
    return count


def _reindex_topology(
    old_topology: SteinerTopology,
    new_n_terminals: int,
) -> list[tuple[int, int]]:
    """Re-index edges when expanding from *n-1* to *n* terminals.

    Terminal indices (< old n_terminals) stay the same.
    Steiner indices (>= old n_terminals) shift up by 1 to make room for the
    new terminal that will occupy index ``new_n_terminals - 1``.

    Args:
        old_topology: Topology for n-1 terminals.
        new_n_terminals: The new terminal count *n*.

    Returns:
        Re-indexed edge list.

    Example:
        >>> _reindex_topology(SteinerTopology(3, 1, [(0,3),(1,3),(2,3)]), 4)
        [(0, 4), (1, 4), (2, 4)]
    """
    old_n = old_topology.n_terminals

    def _map(idx: int) -> int:
        return idx if idx < old_n else idx + 1

    return [(_map(u), _map(v)) for u, v in old_topology.edges]


def _insert_on_edge(
    reindexed_edges: list[tuple[int, int]],
    edge_to_split: tuple[int, int],
    new_terminal_idx: int,
    new_steiner_idx: int,
) -> list[tuple[int, int]]:
    """Split *edge_to_split* and attach a new terminal via a new Steiner node.

    Replaces ``(u, v)`` with ``(u, s_new), (s_new, v), (t_new, s_new)``.

    Args:
        reindexed_edges: Current edge list (already re-indexed).
        edge_to_split: The ``(u, v)`` edge to split.
        new_terminal_idx: Index of the new terminal.
        new_steiner_idx: Index of the new Steiner point.

    Returns:
        New edge list with the insertion applied.

    Example:
        >>> _insert_on_edge([(0,4),(1,4),(2,4)], (1,4), 3, 5)
        [(0, 4), (2, 4), (1, 5), (5, 4), (3, 5)]
    """
    u, v = edge_to_split
    new_edges = [e for e in reindexed_edges if e != (u, v)]
    new_edges.extend([
        (u, new_steiner_idx),
        (new_steiner_idx, v),
        (new_terminal_idx, new_steiner_idx),
    ])
    return new_edges


def generate_full_topologies(n: int) -> list[SteinerTopology]:
    """Generate every distinct full Steiner topology for *n* terminals.

    A full topology has *n* degree-1 terminals and *n - 2* degree-3 Steiner
    points (for n >= 3).  The count follows T(n) = (2n-5)!! starting from
    T(3) = 1.

    Args:
        n: Number of terminals (>= 2).

    Returns:
        List of ``SteinerTopology`` objects, each validated.

    Raises:
        ValueError: If *n* < 2.

    Example:
        >>> len(generate_full_topologies(4))
        3
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")

    if n == 2:
        return [SteinerTopology(n_terminals=2, n_steiner_points=0, edges=[(0, 1)])]

    if n == 3:
        return [
            SteinerTopology(
                n_terminals=3,
                n_steiner_points=1,
                edges=[(0, 3), (1, 3), (2, 3)],
            )
        ]

    prev = generate_full_topologies(n - 1)
    result: list[SteinerTopology] = []

    new_terminal_idx = n - 1
    new_steiner_idx = 2 * n - 3  # last Steiner index in the new topology

    for topo in prev:
        reindexed = _reindex_topology(topo, n)
        for edge in reindexed:
            new_edges = _insert_on_edge(
                reindexed, edge, new_terminal_idx, new_steiner_idx
            )
            result.append(
                SteinerTopology(
                    n_terminals=n,
                    n_steiner_points=n - 2,
                    edges=new_edges,
                )
            )

    # ---- sanity checks before returning ----
    expected = expected_topology_count(n)
    assert len(result) == expected, (
        f"Generated {len(result)} topologies, expected {expected}"
    )
    for topo in result:
        assert topo.validate(), f"Invalid topology: {topo.edges}"

    return result


def generate_all_topologies(n: int) -> list[SteinerTopology]:
    """Generate all candidate topologies for *n* terminals.

    Currently returns only the full topologies (s = n-2 Steiner points).
    The solver should additionally evaluate MST as a fallback.

    Args:
        n: Number of terminals (>= 2).

    Returns:
        List of ``SteinerTopology`` objects.

    Example:
        >>> len(generate_all_topologies(4))
        3
    """
    return generate_full_topologies(n)


def topology_to_adjacency(topology: SteinerTopology) -> dict[int, list[int]]:
    """Convert a topology to a sorted adjacency-list dictionary.

    Args:
        topology: A ``SteinerTopology``.

    Returns:
        ``{node_idx: sorted_list_of_neighbors}`` for every node.

    Example:
        >>> topology_to_adjacency(SteinerTopology(3, 1, [(0,3),(1,3),(2,3)]))
        {0: [3], 1: [3], 2: [3], 3: [0, 1, 2]}
    """
    adj: dict[int, list[int]] = {
        i: [] for i in range(topology.n_total_points)
    }
    for u, v in topology.edges:
        adj[u].append(v)
        adj[v].append(u)
    for lst in adj.values():
        lst.sort()
    return adj
