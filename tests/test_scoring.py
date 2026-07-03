"""Unit tests for the weighted scoring module."""

from __future__ import annotations

import pytest
import pandas as pd

from record_linker.config import FieldConfig
from record_linker.models import MatchResult, FieldScore
from record_linker.scoring import score_pair, score_pairs_batch, _is_missing


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_series(**kwargs: object) -> pd.Series:  # type: ignore[type-arg]
    """Create a pd.Series from keyword arguments."""
    return pd.Series(kwargs)


# ---------------------------------------------------------------------------
# score_pair
# ---------------------------------------------------------------------------


class TestScorePair:
    def test_identical_records_confidence_one(self) -> None:
        fields = [FieldConfig("name", comparator="exact", weight=1.0)]
        a = make_series(name="Alice")
        b = make_series(name="Alice")
        result = score_pair(0, 1, a, b, fields, threshold=0.7)
        assert result.confidence == pytest.approx(1.0)

    def test_different_records_confidence_zero(self) -> None:
        fields = [FieldConfig("name", comparator="exact", weight=1.0)]
        a = make_series(name="Alice")
        b = make_series(name="Bob")
        result = score_pair(0, 1, a, b, fields, threshold=0.7)
        assert result.confidence == pytest.approx(0.0)

    def test_is_match_true_at_threshold(self) -> None:
        fields = [FieldConfig("name", comparator="exact", weight=1.0)]
        a = make_series(name="Alice")
        b = make_series(name="Alice")
        result = score_pair(0, 1, a, b, fields, threshold=1.0)
        assert result.is_match is True

    def test_is_match_false_below_threshold(self) -> None:
        fields = [FieldConfig("name", comparator="exact", weight=1.0)]
        a = make_series(name="Alice")
        b = make_series(name="Bob")
        result = score_pair(0, 1, a, b, fields, threshold=0.5)
        assert result.is_match is False

    def test_is_match_exactly_at_threshold(self) -> None:
        # exact comparator: "Alice" vs "Alice" → 1.0; threshold=1.0 → match
        fields = [FieldConfig("name", comparator="exact", weight=1.0)]
        a = make_series(name="Alice")
        b = make_series(name="Alice")
        result = score_pair(0, 1, a, b, fields, threshold=1.0)
        assert result.is_match is True

    def test_weighted_average_unequal_weights(self) -> None:
        # field1: score=1.0, weight=3.0
        # field2: score=0.0, weight=1.0
        # expected: (1.0*3 + 0.0*1) / (3+1) = 0.75
        fields = [
            FieldConfig("a", comparator="exact", weight=3.0),
            FieldConfig("b", comparator="exact", weight=1.0),
        ]
        rec_a = make_series(a="same", b="different_a")
        rec_b = make_series(a="same", b="different_b")
        result = score_pair(0, 1, rec_a, rec_b, fields, threshold=0.7)
        assert result.confidence == pytest.approx(0.75)

    def test_single_field_config(self) -> None:
        fields = [FieldConfig("name", comparator="jaro_winkler", weight=1.0)]
        a = make_series(name="Alice")
        b = make_series(name="Alice")
        result = score_pair(0, 1, a, b, fields, threshold=0.7)
        assert result.confidence == pytest.approx(1.0)
        assert len(result.field_scores) == 1

    def test_missing_value_uses_missing_score(self) -> None:
        fields = [FieldConfig("name", comparator="exact", weight=1.0, missing_score=0.5)]
        a = make_series(name=None)
        b = make_series(name="Alice")
        result = score_pair(0, 1, a, b, fields, threshold=0.7)
        assert result.confidence == pytest.approx(0.5)

    def test_both_missing_uses_missing_score(self) -> None:
        fields = [FieldConfig("name", comparator="exact", weight=1.0, missing_score=0.3)]
        a = make_series(name=None)
        b = make_series(name=None)
        result = score_pair(0, 1, a, b, fields, threshold=0.7)
        assert result.confidence == pytest.approx(0.3)

    def test_field_scores_populated(self) -> None:
        fields = [
            FieldConfig("first", comparator="exact", weight=1.0),
            FieldConfig("last", comparator="exact", weight=2.0),
        ]
        a = make_series(first="Alice", last="Smith")
        b = make_series(first="Alice", last="Smith")
        result = score_pair(0, 1, a, b, fields, threshold=0.7)
        assert len(result.field_scores) == 2
        assert result.field_scores[0].field_name == "first"
        assert result.field_scores[1].field_name == "last"

    def test_field_score_attributes(self) -> None:
        fields = [FieldConfig("name", comparator="jaro_winkler", weight=2.5)]
        a = make_series(name="Alice")
        b = make_series(name="Alice")
        result = score_pair(0, 1, a, b, fields, threshold=0.7)
        fs = result.field_scores[0]
        assert fs.field_name == "name"
        assert fs.comparator == "jaro_winkler"
        assert fs.weight == pytest.approx(2.5)
        assert fs.score == pytest.approx(1.0)

    def test_indices_stored_correctly(self) -> None:
        fields = [FieldConfig("name", comparator="exact", weight=1.0)]
        a = make_series(name="Alice")
        b = make_series(name="Bob")
        result = score_pair(42, 99, a, b, fields, threshold=0.7)
        assert result.idx_a == 42
        assert result.idx_b == 99

    def test_all_zero_scores_confidence_zero(self) -> None:
        fields = [
            FieldConfig("a", comparator="exact", weight=1.0),
            FieldConfig("b", comparator="exact", weight=1.0),
        ]
        a = make_series(a="x", b="x")
        b = make_series(a="y", b="y")
        result = score_pair(0, 1, a, b, fields, threshold=0.5)
        assert result.confidence == pytest.approx(0.0)

    def test_all_one_scores_confidence_one(self) -> None:
        fields = [
            FieldConfig("a", comparator="exact", weight=1.0),
            FieldConfig("b", comparator="exact", weight=1.0),
        ]
        a = make_series(a="x", b="y")
        b = make_series(a="x", b="y")
        result = score_pair(0, 1, a, b, fields, threshold=0.5)
        assert result.confidence == pytest.approx(1.0)

    def test_nan_field_uses_missing_score(self) -> None:
        import math
        fields = [FieldConfig("val", comparator="numeric", weight=1.0, missing_score=0.25)]
        a = make_series(val=float("nan"))
        b = make_series(val=5.0)
        result = score_pair(0, 1, a, b, fields, threshold=0.7)
        assert result.confidence == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# score_pairs_batch
# ---------------------------------------------------------------------------


class TestScorePairsBatch:
    def test_empty_pairs_returns_empty(self) -> None:
        df = pd.DataFrame({"name": ["Alice", "Bob"]})
        fields = [FieldConfig("name", comparator="exact", weight=1.0)]
        results = score_pairs_batch([], df, fields, threshold=0.7)
        assert results == []

    def test_single_pair(self) -> None:
        df = pd.DataFrame({"name": ["Alice", "Alice"]})
        fields = [FieldConfig("name", comparator="exact", weight=1.0)]
        results = score_pairs_batch([(0, 1)], df, fields, threshold=0.7)
        assert len(results) == 1
        assert results[0].confidence == pytest.approx(1.0)

    def test_multiple_pairs(self) -> None:
        df = pd.DataFrame({"name": ["Alice", "Alice", "Bob"]})
        fields = [FieldConfig("name", comparator="exact", weight=1.0)]
        results = score_pairs_batch([(0, 1), (0, 2), (1, 2)], df, fields, threshold=0.7)
        assert len(results) == 3

    def test_batching_produces_same_results(self) -> None:
        df = pd.DataFrame({"name": [f"Person{i}" for i in range(10)]})
        fields = [FieldConfig("name", comparator="jaro_winkler", weight=1.0)]
        pairs = [(i, j) for i in range(10) for j in range(i + 1, 10)]

        results_large_batch = score_pairs_batch(pairs, df, fields, threshold=0.5, batch_size=100)
        results_small_batch = score_pairs_batch(pairs, df, fields, threshold=0.5, batch_size=3)

        assert len(results_large_batch) == len(results_small_batch)
        for r1, r2 in zip(results_large_batch, results_small_batch):
            assert r1.confidence == pytest.approx(r2.confidence)


# ---------------------------------------------------------------------------
# _is_missing
# ---------------------------------------------------------------------------


class TestIsMissing:
    def test_none_is_missing(self) -> None:
        assert _is_missing(None) is True

    def test_nan_float_is_missing(self) -> None:
        assert _is_missing(float("nan")) is True

    def test_zero_is_not_missing(self) -> None:
        assert _is_missing(0) is False

    def test_empty_string_is_not_missing(self) -> None:
        # Empty string is NOT treated as missing by _is_missing
        # (missing_score is for None/NaN only)
        assert _is_missing("") is False

    def test_string_is_not_missing(self) -> None:
        assert _is_missing("hello") is False

    def test_integer_is_not_missing(self) -> None:
        assert _is_missing(42) is False

    def test_false_is_not_missing(self) -> None:
        assert _is_missing(False) is False
