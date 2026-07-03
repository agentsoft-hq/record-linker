"""Unit tests for all comparator functions."""

from __future__ import annotations

import math

import pytest

from record_linker.comparators import (
    compare_date,
    compare_exact,
    compare_jaro_winkler,
    compare_numeric,
    compare_token_sort,
    get_comparator,
    COMPARATOR_REGISTRY,
)
from record_linker.exceptions import InvalidComparatorError


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class TestComparatorRegistry:
    def test_all_expected_comparators_registered(self) -> None:
        expected = {"jaro_winkler", "token_sort", "exact", "numeric", "date"}
        assert expected == set(COMPARATOR_REGISTRY.keys())

    def test_get_comparator_returns_callable(self) -> None:
        fn = get_comparator("exact")
        assert callable(fn)

    def test_get_comparator_unknown_raises(self) -> None:
        with pytest.raises(InvalidComparatorError, match="fuzzy"):
            get_comparator("fuzzy")

    def test_get_comparator_invalid_lists_valid_names(self) -> None:
        with pytest.raises(InvalidComparatorError, match="jaro_winkler"):
            get_comparator("bad_name")


# ---------------------------------------------------------------------------
# jaro_winkler
# ---------------------------------------------------------------------------


class TestJaroWinkler:
    def test_identical_strings_return_one(self) -> None:
        assert compare_jaro_winkler("Alice", "Alice") == pytest.approx(1.0)

    def test_completely_different_returns_low(self) -> None:
        score = compare_jaro_winkler("Alice", "Zxqwerty")
        assert score < 0.5

    def test_similar_names_high_score(self) -> None:
        score = compare_jaro_winkler("Smith", "Smyth")
        assert score > 0.8

    def test_score_in_range(self) -> None:
        score = compare_jaro_winkler("hello", "world")
        assert 0.0 <= score <= 1.0

    def test_empty_strings(self) -> None:
        score = compare_jaro_winkler("", "")
        assert score == pytest.approx(1.0)

    def test_one_empty_string(self) -> None:
        score = compare_jaro_winkler("Alice", "")
        assert 0.0 <= score <= 1.0

    def test_unicode_no_error(self) -> None:
        score = compare_jaro_winkler("محمد", "محمد")
        assert score == pytest.approx(1.0)

    def test_cyrillic_no_error(self) -> None:
        score = compare_jaro_winkler("Иван", "Иван")
        assert score == pytest.approx(1.0)

    def test_chinese_no_error(self) -> None:
        score = compare_jaro_winkler("张伟", "张伟")
        assert score == pytest.approx(1.0)

    def test_non_string_converted(self) -> None:
        score = compare_jaro_winkler(123, 123)
        assert score == pytest.approx(1.0)

    def test_prefix_match_boosted(self) -> None:
        # Jaro-Winkler gives extra weight to matching prefixes
        score_prefix = compare_jaro_winkler("Johnson", "Johnston")
        score_suffix = compare_jaro_winkler("nohsnhoj", "nohsntoj")
        assert score_prefix >= score_suffix


# ---------------------------------------------------------------------------
# token_sort
# ---------------------------------------------------------------------------


class TestTokenSort:
    def test_identical_strings_return_one(self) -> None:
        assert compare_token_sort("Main Street 123", "Main Street 123") == pytest.approx(1.0)

    def test_reordered_tokens_return_one(self) -> None:
        assert compare_token_sort("123 Main Street", "Main Street 123") == pytest.approx(1.0)

    def test_completely_different_returns_low(self) -> None:
        score = compare_token_sort("123 Main Street", "999 Oak Avenue")
        assert score < 0.5

    def test_score_in_range(self) -> None:
        score = compare_token_sort("hello world", "world hello")
        assert 0.0 <= score <= 1.0

    def test_partial_match(self) -> None:
        score = compare_token_sort("123 Main St", "123 Main Street Apt 2")
        assert 0.5 < score < 1.0

    def test_empty_strings(self) -> None:
        score = compare_token_sort("", "")
        assert score == pytest.approx(1.0)

    def test_unicode_no_error(self) -> None:
        score = compare_token_sort("محمد علي", "علي محمد")
        assert 0.0 <= score <= 1.0

    def test_non_string_converted(self) -> None:
        score = compare_token_sort(42, 42)
        assert score == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# exact
# ---------------------------------------------------------------------------


class TestExact:
    def test_identical_returns_one(self) -> None:
        assert compare_exact("555-1234", "555-1234") == pytest.approx(1.0)

    def test_different_returns_zero(self) -> None:
        assert compare_exact("555-1234", "555-5678") == pytest.approx(0.0)

    def test_case_sensitive(self) -> None:
        assert compare_exact("Alice", "alice") == pytest.approx(0.0)

    def test_numeric_identical(self) -> None:
        assert compare_exact(42, 42) == pytest.approx(1.0)

    def test_numeric_different(self) -> None:
        assert compare_exact(42, 43) == pytest.approx(0.0)

    def test_empty_strings(self) -> None:
        assert compare_exact("", "") == pytest.approx(1.0)

    def test_score_is_binary(self) -> None:
        for a, b in [("x", "x"), ("x", "y"), ("", "x"), (1, 2)]:
            score = compare_exact(a, b)
            assert score in (0.0, 1.0)

    def test_unicode_identical(self) -> None:
        assert compare_exact("张伟", "张伟") == pytest.approx(1.0)

    def test_unicode_different(self) -> None:
        assert compare_exact("张伟", "张威") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# numeric
# ---------------------------------------------------------------------------


class TestNumeric:
    def test_identical_integers_return_one(self) -> None:
        assert compare_numeric(1990, 1990) == pytest.approx(1.0)

    def test_identical_floats_return_one(self) -> None:
        assert compare_numeric(25.5, 25.5) == pytest.approx(1.0)

    def test_difference_equals_max_diff_returns_zero(self) -> None:
        assert compare_numeric(0, 10, max_diff=10) == pytest.approx(0.0)

    def test_difference_exceeds_max_diff_returns_zero(self) -> None:
        assert compare_numeric(0, 20, max_diff=10) == pytest.approx(0.0)

    def test_partial_difference(self) -> None:
        score = compare_numeric(1990, 1991, max_diff=10)
        assert score == pytest.approx(0.9)

    def test_default_max_diff_is_ten(self) -> None:
        score = compare_numeric(5, 10)
        assert score == pytest.approx(0.5)

    def test_score_in_range(self) -> None:
        for a, b in [(0, 5), (100, 95), (3.14, 2.71)]:
            score = compare_numeric(a, b, max_diff=10)
            assert 0.0 <= score <= 1.0

    def test_negative_values(self) -> None:
        score = compare_numeric(-5, -3, max_diff=10)
        assert score == pytest.approx(0.8)

    def test_float_precision(self) -> None:
        score = compare_numeric(1.0, 1.5, max_diff=5.0)
        assert score == pytest.approx(0.9)

    def test_zero_max_diff_identical(self) -> None:
        score = compare_numeric(5, 5, max_diff=0)
        assert score == pytest.approx(1.0)

    def test_zero_max_diff_different(self) -> None:
        score = compare_numeric(5, 6, max_diff=0)
        assert score == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# date
# ---------------------------------------------------------------------------


class TestDate:
    def test_identical_dates_return_one(self) -> None:
        assert compare_date("2000-01-01", "2000-01-01") == pytest.approx(1.0)

    def test_iso_format(self) -> None:
        score = compare_date("2000-01-01", "2000-01-15", max_days=365)
        assert score == pytest.approx(1.0 - 14 / 365)

    def test_us_format(self) -> None:
        # MM/DD/YYYY
        score = compare_date("01/15/2000", "2000-01-15", max_days=365)
        assert score == pytest.approx(1.0)

    def test_eu_format_dd_mm_yyyy(self) -> None:
        # DD-MM-YYYY — pandas dayfirst=True fallback
        score = compare_date("15-01-2000", "2000-01-15", max_days=365)
        assert score == pytest.approx(1.0)

    def test_slash_eu_format(self) -> None:
        score = compare_date("15/01/2000", "2000-01-15", max_days=365)
        assert score == pytest.approx(1.0)

    def test_difference_at_max_days_returns_zero(self) -> None:
        assert compare_date("2000-01-01", "2001-01-01", max_days=365) == pytest.approx(0.0)

    def test_difference_exceeds_max_days_returns_zero(self) -> None:
        score = compare_date("2000-01-01", "2002-01-01", max_days=365)
        assert score == pytest.approx(0.0)

    def test_score_in_range(self) -> None:
        score = compare_date("2000-01-01", "2000-06-01", max_days=365)
        assert 0.0 <= score <= 1.0

    def test_invalid_date_returns_zero_with_warning(self) -> None:
        with pytest.warns(UserWarning, match="Could not parse date"):
            score = compare_date("not-a-date", "2000-01-01")
        assert score == pytest.approx(0.0)

    def test_both_invalid_returns_zero(self) -> None:
        with pytest.warns(UserWarning):
            score = compare_date("bad", "also-bad")
        assert score == pytest.approx(0.0)

    def test_default_max_days_is_365(self) -> None:
        # 182 days apart with default max_days=365
        score = compare_date("2000-01-01", "2000-07-01")
        expected = max(0.0, 1.0 - 182 / 365)
        assert score == pytest.approx(expected, abs=0.01)

    def test_zero_max_days_identical(self) -> None:
        score = compare_date("2000-01-01", "2000-01-01", max_days=0)
        assert score == pytest.approx(1.0)

    def test_zero_max_days_different(self) -> None:
        score = compare_date("2000-01-01", "2000-01-02", max_days=0)
        assert score == pytest.approx(0.0)

    def test_pandas_timestamp_input(self) -> None:
        import pandas as pd
        ts = pd.Timestamp("2000-01-01")
        assert compare_date(ts, ts) == pytest.approx(1.0)
