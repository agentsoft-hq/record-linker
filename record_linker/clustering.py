"""Clustering algorithms for record-linker.

Provides two clustering strategies:

- ``connected_components``: Union-Find based; groups all transitively
  connected matches into a single cluster. Maximises recall.
- ``single_linkage``: Greedy merge sorted by confidence descending.
  Produces tighter, more conservative clusters.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from record_linker.models import MatchResult


ClusterMethod = Literal["connected_components", "single_linkage"]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def cluster_matches(
    match_results: list[MatchResult],
    all_indices: list[int],
    method: ClusterMethod = "connected_components",
) -> tuple[dict[int, int], dict[int, float]]:
    """Assign cluster IDs and confidence scores to all record indices.

    Parameters
    ----------
    match_results : list[MatchResult]
        Match pairs with ``is_match=True``.
    all_indices : list[int]
        All record indices in the DataFrame (including singletons).
    method : ClusterMethod
        Clustering algorithm to use.

    Returns
    -------
    tuple[dict[int, int], dict[int, float]]
        A tuple of:

        - ``cluster_id_map``: mapping from record index → cluster ID
        - ``cluster_confidence_map``: mapping from record index → cluster confidence

        Singleton records receive a unique cluster ID and confidence 1.0.

    Examples
    --------
    >>> results = [MatchResult(0, 1, 0.9, True, []), MatchResult(1, 2, 0.8, True, [])]
    >>> id_map, conf_map = cluster_matches(results, [0, 1, 2, 3])
    >>> id_map[0] == id_map[1] == id_map[2]  # transitive
    True
    >>> id_map[3] != id_map[0]               # singleton separate
    True
    """
    matches = [r for r in match_results if r.is_match]

    if method == "connected_components":
        return _connected_components(matches, all_indices)
    elif method == "single_linkage":
        return _single_linkage(matches, all_indices)
    else:
        raise ValueError(f"Unknown cluster_method: '{method}'")  # pragma: no cover


# ---------------------------------------------------------------------------
# Connected components (Union-Find)
# ---------------------------------------------------------------------------


class _UnionFind:
    """Simple Union-Find (Disjoint Set Union) data structure."""

    def __init__(self, elements: list[int]) -> None:
        self._parent: dict[int, int] = {e: e for e in elements}
        self._rank: dict[int, int] = {e: 0 for e in elements}

    def find(self, x: int) -> int:
        """Find root with path compression."""
        if self._parent[x] != x:
            self._parent[x] = self.find(self._parent[x])
        return self._parent[x]

    def union(self, x: int, y: int) -> None:
        """Merge the sets containing x and y."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self._rank[rx] < self._rank[ry]:
            rx, ry = ry, rx
        self._parent[ry] = rx
        if self._rank[rx] == self._rank[ry]:
            self._rank[rx] += 1


def _connected_components(
    matches: list[MatchResult],
    all_indices: list[int],
) -> tuple[dict[int, int], dict[int, float]]:
    """Cluster via Union-Find connected components."""
    uf = _UnionFind(all_indices)

    for mr in matches:
        uf.union(mr.idx_a, mr.idx_b)

    # Assign sequential cluster IDs
    root_to_cluster: dict[int, int] = {}
    cluster_id_map: dict[int, int] = {}
    next_id = 0

    for idx in all_indices:
        root = uf.find(idx)
        if root not in root_to_cluster:
            root_to_cluster[root] = next_id
            next_id += 1
        cluster_id_map[idx] = root_to_cluster[root]

    cluster_confidence_map = _compute_cluster_confidences(
        matches, cluster_id_map, all_indices
    )
    return cluster_id_map, cluster_confidence_map


# ---------------------------------------------------------------------------
# Single linkage (greedy)
# ---------------------------------------------------------------------------


def _single_linkage(
    matches: list[MatchResult],
    all_indices: list[int],
) -> tuple[dict[int, int], dict[int, float]]:
    """Cluster via greedy single-linkage (sorted by confidence descending)."""
    # Sort matches by confidence descending so high-confidence pairs merge first
    sorted_matches = sorted(matches, key=lambda m: m.confidence, reverse=True)

    # Each record starts in its own cluster
    cluster_id_map: dict[int, int] = {idx: idx for idx in all_indices}

    for mr in sorted_matches:
        ca = cluster_id_map[mr.idx_a]
        cb = cluster_id_map[mr.idx_b]
        if ca == cb:
            continue
        # Merge the smaller cluster ID into the larger one (deterministic)
        target = min(ca, cb)
        source = max(ca, cb)
        for idx in all_indices:
            if cluster_id_map[idx] == source:
                cluster_id_map[idx] = target

    # Re-number clusters as sequential integers
    seen: dict[int, int] = {}
    next_id = 0
    final_map: dict[int, int] = {}
    for idx in all_indices:
        old_id = cluster_id_map[idx]
        if old_id not in seen:
            seen[old_id] = next_id
            next_id += 1
        final_map[idx] = seen[old_id]

    cluster_confidence_map = _compute_cluster_confidences(matches, final_map, all_indices)
    return final_map, cluster_confidence_map


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _compute_cluster_confidences(
    matches: list[MatchResult],
    cluster_id_map: dict[int, int],
    all_indices: list[int],
) -> dict[int, float]:
    """Compute mean pairwise confidence for each cluster.

    Singletons (clusters with no matched pairs) receive confidence 1.0.
    """
    # Accumulate confidences per cluster ID
    cluster_confidences: dict[int, list[float]] = defaultdict(list)

    for mr in matches:
        cid = cluster_id_map[mr.idx_a]
        cluster_confidences[cid].append(mr.confidence)

    # Build per-record confidence map
    record_confidence_map: dict[int, float] = {}
    for idx in all_indices:
        cid = cluster_id_map[idx]
        confs = cluster_confidences.get(cid, [])
        record_confidence_map[idx] = sum(confs) / len(confs) if confs else 1.0

    return record_confidence_map
