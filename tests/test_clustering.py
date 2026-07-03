"""Unit tests for clustering algorithms."""

from __future__ import annotations

import pytest

from record_linker.clustering import cluster_matches, _UnionFind
from record_linker.models import MatchResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_match(idx_a: int, idx_b: int, confidence: float = 0.9) -> MatchResult:
    """Create a MatchResult with is_match=True."""
    return MatchResult(
        idx_a=idx_a,
        idx_b=idx_b,
        confidence=confidence,
        is_match=True,
        field_scores=[],
    )


def make_no_match(idx_a: int, idx_b: int, confidence: float = 0.3) -> MatchResult:
    """Create a MatchResult with is_match=False."""
    return MatchResult(
        idx_a=idx_a,
        idx_b=idx_b,
        confidence=confidence,
        is_match=False,
        field_scores=[],
    )


# ---------------------------------------------------------------------------
# UnionFind
# ---------------------------------------------------------------------------


class TestUnionFind:
    def test_each_element_own_root(self) -> None:
        uf = _UnionFind([0, 1, 2])
        assert uf.find(0) == 0
        assert uf.find(1) == 1
        assert uf.find(2) == 2

    def test_union_merges_sets(self) -> None:
        uf = _UnionFind([0, 1, 2])
        uf.union(0, 1)
        assert uf.find(0) == uf.find(1)

    def test_find_after_multiple_unions(self) -> None:
        uf = _UnionFind([0, 1, 2, 3])
        uf.union(0, 1)
        uf.union(1, 2)
        assert uf.find(0) == uf.find(2)

    def test_path_compression(self) -> None:
        uf = _UnionFind([0, 1, 2, 3, 4])
        uf.union(0, 1)
        uf.union(1, 2)
        uf.union(2, 3)
        uf.union(3, 4)
        root = uf.find(4)
        # After path compression, all should point to same root
        assert uf.find(0) == root

    def test_union_same_set_no_op(self) -> None:
        uf = _UnionFind([0, 1])
        uf.union(0, 1)
        uf.union(0, 1)  # Should not raise
        assert uf.find(0) == uf.find(1)


# ---------------------------------------------------------------------------
# Connected components clustering
# ---------------------------------------------------------------------------


class TestConnectedComponents:
    def test_transitive_matches_same_cluster(self) -> None:
        # A-B match, B-C match → A, B, C in same cluster
        matches = [make_match(0, 1), make_match(1, 2)]
        all_indices = [0, 1, 2, 3]
        id_map, _ = cluster_matches(matches, all_indices, method="connected_components")
        assert id_map[0] == id_map[1] == id_map[2]
        assert id_map[3] != id_map[0]

    def test_no_matches_all_singletons(self) -> None:
        matches: list[MatchResult] = []
        all_indices = [0, 1, 2]
        id_map, _ = cluster_matches(matches, all_indices, method="connected_components")
        # All different cluster IDs
        assert len(set(id_map.values())) == 3

    def test_every_record_in_exactly_one_cluster(self) -> None:
        matches = [make_match(0, 1, 0.9), make_match(2, 3, 0.85)]
        all_indices = [0, 1, 2, 3, 4]
        id_map, _ = cluster_matches(matches, all_indices, method="connected_components")
        assert set(id_map.keys()) == {0, 1, 2, 3, 4}

    def test_cluster_ids_are_sequential(self) -> None:
        matches = [make_match(0, 1)]
        all_indices = [0, 1, 2, 3]
        id_map, _ = cluster_matches(matches, all_indices, method="connected_components")
        cluster_ids = sorted(set(id_map.values()))
        assert cluster_ids == list(range(len(cluster_ids)))

    def test_non_match_results_ignored(self) -> None:
        matches = [make_match(0, 1), make_no_match(1, 2, 0.3)]
        all_indices = [0, 1, 2]
        id_map, _ = cluster_matches(matches, all_indices, method="connected_components")
        # Only 0 and 1 should be in the same cluster; 2 is separate
        assert id_map[0] == id_map[1]
        assert id_map[2] != id_map[0]

    def test_cluster_confidence_mean_of_pairs(self) -> None:
        # Cluster {0, 1, 2}: pairs (0,1)=0.9 and (1,2)=0.8 → mean=0.85
        matches = [make_match(0, 1, 0.9), make_match(1, 2, 0.8)]
        all_indices = [0, 1, 2]
        id_map, conf_map = cluster_matches(matches, all_indices, method="connected_components")
        # All in same cluster
        assert id_map[0] == id_map[1] == id_map[2]
        expected_conf = (0.9 + 0.8) / 2
        assert conf_map[0] == pytest.approx(expected_conf)
        assert conf_map[1] == pytest.approx(expected_conf)
        assert conf_map[2] == pytest.approx(expected_conf)

    def test_singleton_confidence_is_one(self) -> None:
        matches: list[MatchResult] = []
        all_indices = [0, 1, 2]
        _, conf_map = cluster_matches(matches, all_indices, method="connected_components")
        for idx in all_indices:
            assert conf_map[idx] == pytest.approx(1.0)

    def test_two_separate_clusters(self) -> None:
        matches = [make_match(0, 1, 0.9), make_match(2, 3, 0.8)]
        all_indices = [0, 1, 2, 3]
        id_map, _ = cluster_matches(matches, all_indices, method="connected_components")
        assert id_map[0] == id_map[1]
        assert id_map[2] == id_map[3]
        assert id_map[0] != id_map[2]

    def test_all_records_in_one_cluster(self) -> None:
        matches = [make_match(0, 1), make_match(1, 2), make_match(2, 3)]
        all_indices = [0, 1, 2, 3]
        id_map, _ = cluster_matches(matches, all_indices, method="connected_components")
        assert len(set(id_map.values())) == 1

    def test_empty_indices(self) -> None:
        id_map, conf_map = cluster_matches([], [], method="connected_components")
        assert id_map == {}
        assert conf_map == {}


# ---------------------------------------------------------------------------
# Single linkage clustering
# ---------------------------------------------------------------------------


class TestSingleLinkage:
    def test_transitive_matches_same_cluster(self) -> None:
        matches = [make_match(0, 1, 0.9), make_match(1, 2, 0.8)]
        all_indices = [0, 1, 2, 3]
        id_map, _ = cluster_matches(matches, all_indices, method="single_linkage")
        assert id_map[0] == id_map[1] == id_map[2]
        assert id_map[3] != id_map[0]

    def test_no_matches_all_singletons(self) -> None:
        matches: list[MatchResult] = []
        all_indices = [0, 1, 2]
        id_map, _ = cluster_matches(matches, all_indices, method="single_linkage")
        assert len(set(id_map.values())) == 3

    def test_every_record_in_exactly_one_cluster(self) -> None:
        matches = [make_match(0, 1)]
        all_indices = [0, 1, 2, 3]
        id_map, _ = cluster_matches(matches, all_indices, method="single_linkage")
        assert set(id_map.keys()) == {0, 1, 2, 3}

    def test_singleton_confidence_is_one(self) -> None:
        matches: list[MatchResult] = []
        all_indices = [0, 1, 2]
        _, conf_map = cluster_matches(matches, all_indices, method="single_linkage")
        for idx in all_indices:
            assert conf_map[idx] == pytest.approx(1.0)

    def test_cluster_ids_are_sequential(self) -> None:
        matches = [make_match(0, 1)]
        all_indices = [0, 1, 2, 3]
        id_map, _ = cluster_matches(matches, all_indices, method="single_linkage")
        cluster_ids = sorted(set(id_map.values()))
        assert cluster_ids == list(range(len(cluster_ids)))

    def test_high_confidence_pairs_merged_first(self) -> None:
        # With single linkage, high-confidence pairs merge first.
        # Pairs: (0,1)=0.95, (1,2)=0.5, (2,3)=0.95
        # After sorting: (0,1) and (2,3) merge first, then (1,2) merges all
        matches = [
            make_match(0, 1, 0.95),
            make_match(1, 2, 0.50),
            make_match(2, 3, 0.95),
        ]
        all_indices = [0, 1, 2, 3]
        id_map, _ = cluster_matches(matches, all_indices, method="single_linkage")
        # All should end up in one cluster since (1,2) eventually merges them
        assert id_map[0] == id_map[1] == id_map[2] == id_map[3]

    def test_non_match_results_ignored(self) -> None:
        matches = [make_match(0, 1), make_no_match(1, 2)]
        all_indices = [0, 1, 2]
        id_map, _ = cluster_matches(matches, all_indices, method="single_linkage")
        assert id_map[0] == id_map[1]
        assert id_map[2] != id_map[0]


# ---------------------------------------------------------------------------
# Comparison: connected_components vs single_linkage
# ---------------------------------------------------------------------------


class TestClusterMethodComparison:
    def test_both_methods_cover_all_indices(self) -> None:
        matches = [make_match(0, 1, 0.9), make_match(2, 3, 0.8)]
        all_indices = [0, 1, 2, 3, 4]

        cc_map, _ = cluster_matches(matches, all_indices, method="connected_components")
        sl_map, _ = cluster_matches(matches, all_indices, method="single_linkage")

        assert set(cc_map.keys()) == set(all_indices)
        assert set(sl_map.keys()) == set(all_indices)

    def test_connected_components_is_at_least_as_inclusive(self) -> None:
        # With chain A-B (0.9) and B-C (0.4 — low confidence but still a match),
        # connected components will put A, B, C in same cluster.
        # Single linkage also will (since both are matches).
        matches = [make_match(0, 1, 0.9), make_match(1, 2, 0.4)]
        all_indices = [0, 1, 2]

        cc_map, _ = cluster_matches(matches, all_indices, method="connected_components")
        sl_map, _ = cluster_matches(matches, all_indices, method="single_linkage")

        cc_clusters = len(set(cc_map.values()))
        sl_clusters = len(set(sl_map.values()))

        # Both should produce 1 cluster (all connected)
        assert cc_clusters == 1
        assert sl_clusters == 1
