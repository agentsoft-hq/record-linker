"""Unit tests for the Blocker class and blocking key computation."""

from __future__ import annotations

import pytest
import pandas as pd

from record_linker.blocking import Blocker, _compute_key
from record_linker.config import BlockingRule
from record_linker.exceptions import BlockingRequiredWarning, InvalidBlockingMethodError


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def make_df(**columns: list[object]) -> pd.DataFrame:
    """Create a small DataFrame from keyword-argument column lists."""
    return pd.DataFrame(columns)


# ---------------------------------------------------------------------------
# Blocker initialisation
# ---------------------------------------------------------------------------


class TestBlockerInit:
    def test_invalid_method_raises(self) -> None:
        with pytest.raises(InvalidBlockingMethodError, match="bad_method"):
            Blocker([BlockingRule("name", method="bad_method")])  # type: ignore[arg-type]

    def test_valid_methods_accepted(self) -> None:
        for method in ["exact", "first_n_chars", "soundex", "metaphone", "ngram"]:
            blocker = Blocker([BlockingRule("name", method=method)])  # type: ignore[arg-type]
            assert blocker is not None

    def test_empty_rules_accepted(self) -> None:
        blocker = Blocker([])
        assert blocker is not None


# ---------------------------------------------------------------------------
# Exact blocking
# ---------------------------------------------------------------------------


class TestExactBlocking:
    def test_same_value_same_block(self) -> None:
        df = make_df(city=["New York", "New York", "Chicago"])
        blocker = Blocker([BlockingRule("city", method="exact")])
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs

    def test_different_values_no_pair(self) -> None:
        df = make_df(city=["New York", "Chicago", "Houston"])
        blocker = Blocker([BlockingRule("city", method="exact")])
        pairs = blocker.get_candidate_pairs(df)
        assert len(pairs) == 0

    def test_three_same_values_three_pairs(self) -> None:
        df = make_df(city=["NYC", "NYC", "NYC"])
        blocker = Blocker([BlockingRule("city", method="exact")])
        pairs = blocker.get_candidate_pairs(df)
        assert len(pairs) == 3  # (0,1), (0,2), (1,2)

    def test_null_values_excluded(self) -> None:
        df = make_df(city=[None, None, "Chicago"])
        blocker = Blocker([BlockingRule("city", method="exact")])
        pairs = blocker.get_candidate_pairs(df)
        # None values should not form a block
        assert len(pairs) == 0


# ---------------------------------------------------------------------------
# first_n_chars blocking
# ---------------------------------------------------------------------------


class TestFirstNCharsBlocking:
    def test_default_n_is_3(self) -> None:
        df = make_df(name=["Smith", "Smyth", "Jones"])
        blocker = Blocker([BlockingRule("name", method="first_n_chars")])
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs  # "smi" == "smy"[:3]? No — "smi" vs "smy"
        # Actually "Smith"[:3]="Smi", "Smyth"[:3]="Smy" — different keys
        # So no pair expected; let's verify
        # "Smith"[:3].lower() = "smi", "Smyth"[:3].lower() = "smy" → different
        assert (0, 1) not in pairs

    def test_matching_prefix(self) -> None:
        df = make_df(name=["Johnson", "Johnston", "Smith"])
        blocker = Blocker([BlockingRule("name", method="first_n_chars", kwargs={"n": 4})])
        pairs = blocker.get_candidate_pairs(df)
        # "John"[:4] == "John"[:4]
        assert (0, 1) in pairs
        assert (0, 2) not in pairs

    def test_short_string_handled(self) -> None:
        df = make_df(name=["AB", "AB", "ABCDEF"])
        blocker = Blocker([BlockingRule("name", method="first_n_chars", kwargs={"n": 5})])
        pairs = blocker.get_candidate_pairs(df)
        # "AB"[:5] = "AB", "AB"[:5] = "AB" → match
        assert (0, 1) in pairs

    def test_n_equals_1(self) -> None:
        df = make_df(name=["Alice", "Anna", "Bob"])
        blocker = Blocker([BlockingRule("name", method="first_n_chars", kwargs={"n": 1})])
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs  # "a" == "a"
        assert (0, 2) not in pairs

    def test_case_insensitive(self) -> None:
        df = make_df(name=["Smith", "smith", "SMITH"])
        blocker = Blocker([BlockingRule("name", method="first_n_chars", kwargs={"n": 3})])
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs
        assert (0, 2) in pairs


# ---------------------------------------------------------------------------
# Soundex blocking
# ---------------------------------------------------------------------------


class TestSoundexBlocking:
    def test_smith_smyth_same_block(self) -> None:
        df = make_df(name=["Smith", "Smyth", "Jones"])
        blocker = Blocker([BlockingRule("name", method="soundex")])
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs

    def test_phonetically_different_no_pair(self) -> None:
        df = make_df(name=["Smith", "Jones", "Brown"])
        blocker = Blocker([BlockingRule("name", method="soundex")])
        pairs = blocker.get_candidate_pairs(df)
        assert len(pairs) == 0

    def test_johnson_johnston_same_block(self) -> None:
        df = make_df(name=["Johnson", "Johnston", "Williams"])
        blocker = Blocker([BlockingRule("name", method="soundex")])
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs

    def test_pairs_are_sorted(self) -> None:
        df = make_df(name=["Smith", "Smyth"])
        blocker = Blocker([BlockingRule("name", method="soundex")])
        pairs = blocker.get_candidate_pairs(df)
        for a, b in pairs:
            assert a < b


# ---------------------------------------------------------------------------
# Metaphone blocking
# ---------------------------------------------------------------------------


class TestMetaphoneBlocking:
    def test_smith_smyth_same_block(self) -> None:
        df = make_df(name=["Smith", "Smyth", "Jones"])
        blocker = Blocker([BlockingRule("name", method="metaphone")])
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs

    def test_phonetically_different_no_pair(self) -> None:
        df = make_df(name=["Smith", "Brown", "Davis"])
        blocker = Blocker([BlockingRule("name", method="metaphone")])
        pairs = blocker.get_candidate_pairs(df)
        assert len(pairs) == 0

    def test_katherine_catherine_same_block(self) -> None:
        df = make_df(name=["Katherine", "Catherine", "Smith"])
        blocker = Blocker([BlockingRule("name", method="metaphone")])
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs


# ---------------------------------------------------------------------------
# N-gram blocking
# ---------------------------------------------------------------------------


class TestNgramBlocking:
    def test_identical_strings_same_block(self) -> None:
        df = make_df(name=["Smith", "Smith", "Jones"])
        blocker = Blocker([BlockingRule("name", method="ngram", kwargs={"n": 2})])
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs

    def test_similar_strings_may_share_ngrams(self) -> None:
        # "Smith" and "Smyth" share bigrams "sm", "th"
        df = make_df(name=["Smith", "Smyth"])
        blocker = Blocker([BlockingRule("name", method="ngram", kwargs={"n": 2})])
        pairs = blocker.get_candidate_pairs(df)
        # They share bigrams so they should be in the same block
        assert (0, 1) in pairs

    def test_completely_different_no_pair(self) -> None:
        df = make_df(name=["ab", "xy"])
        blocker = Blocker([BlockingRule("name", method="ngram", kwargs={"n": 2})])
        pairs = blocker.get_candidate_pairs(df)
        assert len(pairs) == 0

    def test_short_string_handled(self) -> None:
        df = make_df(name=["a", "a", "b"])
        blocker = Blocker([BlockingRule("name", method="ngram", kwargs={"n": 2})])
        pairs = blocker.get_candidate_pairs(df)
        # "a" is shorter than n=2; falls back to frozenset(["a"])
        assert (0, 1) in pairs


# ---------------------------------------------------------------------------
# Multiple blocking rules (OR logic)
# ---------------------------------------------------------------------------


class TestMultipleBlockingRules:
    def test_pair_matched_by_any_rule(self) -> None:
        # Row 0 and 1 share soundex on last_name
        # Row 2 and 3 share exact city
        df = pd.DataFrame(
            {
                "last_name": ["Smith", "Smyth", "Jones", "Brown"],
                "city": ["NYC", "LA", "Chicago", "Chicago"],
            }
        )
        blocker = Blocker(
            [
                BlockingRule("last_name", method="soundex"),
                BlockingRule("city", method="exact"),
            ]
        )
        pairs = blocker.get_candidate_pairs(df)
        assert (0, 1) in pairs  # matched by soundex
        assert (2, 3) in pairs  # matched by exact city

    def test_no_duplicate_pairs(self) -> None:
        df = pd.DataFrame(
            {
                "last_name": ["Smith", "Smith"],
                "city": ["NYC", "NYC"],
            }
        )
        blocker = Blocker(
            [
                BlockingRule("last_name", method="exact"),
                BlockingRule("city", method="exact"),
            ]
        )
        pairs = blocker.get_candidate_pairs(df)
        # Pair (0, 1) should appear only once despite matching both rules
        assert pairs.count((0, 1)) == 1

    def test_union_expands_candidates(self) -> None:
        df = pd.DataFrame(
            {
                "last_name": ["Smith", "Smyth", "Jones"],
                "city": ["NYC", "LA", "NYC"],
            }
        )
        single_rule_blocker = Blocker([BlockingRule("last_name", method="soundex")])
        two_rule_blocker = Blocker(
            [
                BlockingRule("last_name", method="soundex"),
                BlockingRule("city", method="exact"),
            ]
        )
        single_pairs = set(single_rule_blocker.get_candidate_pairs(df))
        two_pairs = set(two_rule_blocker.get_candidate_pairs(df))
        assert single_pairs.issubset(two_pairs)
        assert len(two_pairs) >= len(single_pairs)


# ---------------------------------------------------------------------------
# Full cartesian product (no blocking rules)
# ---------------------------------------------------------------------------


class TestNoBlockingRules:
    def test_small_df_works_without_warning(self) -> None:
        df = make_df(name=["Alice", "Bob", "Carol"])
        blocker = Blocker([])
        pairs = blocker.get_candidate_pairs(df)
        assert len(pairs) == 3  # C(3,2) = 3

    def test_large_df_warns(self) -> None:
        import numpy as np
        n = 600
        df = pd.DataFrame({"name": [f"Person{i}" for i in range(n)]})
        blocker = Blocker([])
        with pytest.warns(BlockingRequiredWarning):
            pairs = blocker.get_candidate_pairs(df)
        assert len(pairs) == n * (n - 1) // 2

    def test_empty_df_returns_empty(self) -> None:
        df = pd.DataFrame({"name": []})
        blocker = Blocker([])
        pairs = blocker.get_candidate_pairs(df)
        assert pairs == []

    def test_single_row_returns_empty(self) -> None:
        df = make_df(name=["Alice"])
        blocker = Blocker([])
        pairs = blocker.get_candidate_pairs(df)
        assert pairs == []


# ---------------------------------------------------------------------------
# Compute key helpers
# ---------------------------------------------------------------------------


class TestComputeKey:
    def test_none_returns_none(self) -> None:
        rule = BlockingRule("x", method="exact")
        assert _compute_key(None, rule) is None

    def test_nan_returns_none(self) -> None:
        import math
        rule = BlockingRule("x", method="exact")
        assert _compute_key(float("nan"), rule) is None

    def test_empty_string_returns_none(self) -> None:
        rule = BlockingRule("x", method="exact")
        assert _compute_key("", rule) is None

    def test_whitespace_only_returns_none(self) -> None:
        rule = BlockingRule("x", method="exact")
        assert _compute_key("   ", rule) is None

    def test_exact_key(self) -> None:
        rule = BlockingRule("x", method="exact")
        assert _compute_key("hello", rule) == "hello"

    def test_first_n_chars_key(self) -> None:
        rule = BlockingRule("x", method="first_n_chars", kwargs={"n": 3})
        assert _compute_key("Johnson", rule) == "joh"

    def test_ngram_returns_frozenset(self) -> None:
        rule = BlockingRule("x", method="ngram", kwargs={"n": 2})
        key = _compute_key("ab", rule)
        assert isinstance(key, frozenset)
        assert "ab" in key
