"""Blocking logic for record-linker.

The ``Blocker`` class generates candidate pairs of record indices by
grouping records that share a common blocking key.  Multiple blocking
rules are combined with OR logic: a pair is a candidate if it matches
*any* rule.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from typing import Any

import pandas as pd

try:
    import jellyfish
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "jellyfish is required for phonetic blocking. "
        "Install it with: pip install jellyfish"
    ) from exc

from record_linker.config import BlockingRule
from record_linker.config import VALID_BLOCKING_METHODS
from record_linker.exceptions import BlockingRequiredWarning
from record_linker.exceptions import InvalidBlockingMethodError

_LARGE_PAIR_THRESHOLD = 5_000_000
_FULL_CARTESIAN_WARNING_THRESHOLD = 500


class Blocker:
    """Generate candidate record-index pairs using blocking rules.

    Parameters
    ----------
    rules : list[BlockingRule]
        One or more blocking rules. Multiple rules are unioned (OR logic).

    Examples
    --------
    >>> blocker = Blocker([BlockingRule("last_name", method="soundex")])
    >>> pairs = blocker.get_candidate_pairs(df)
    """

    def __init__(self, rules: list[BlockingRule]) -> None:
        for rule in rules:
            if rule.method not in VALID_BLOCKING_METHODS:
                raise InvalidBlockingMethodError(rule.method, VALID_BLOCKING_METHODS)
        self._rules = rules

    def get_candidate_pairs(self, df: pd.DataFrame) -> list[tuple[int, int]]:
        """Return deduplicated candidate index pairs from all blocking rules.

        Parameters
        ----------
        df : pd.DataFrame
            Source DataFrame. Must contain all fields referenced in the rules.

        Returns
        -------
        list[tuple[int, int]]
            Sorted list of ``(idx_a, idx_b)`` pairs where ``idx_a < idx_b``.

        Warns
        -----
        BlockingRequiredWarning
            If no rules are configured and the DataFrame has > 500 rows.
        UserWarning
            If more than 5 million candidate pairs are generated.
        """
        n = len(df)

        if not self._rules:
            if n > _FULL_CARTESIAN_WARNING_THRESHOLD:
                warnings.warn(
                    f"No blocking rules provided and DataFrame has {n} rows. "
                    f"This will generate {n * (n - 1) // 2:,} candidate pairs, "
                    f"which may be very slow. Consider adding blocking rules.",
                    BlockingRequiredWarning,
                    stacklevel=3,
                )
            return _full_cartesian(df)

        candidate_set: set[tuple[int, int]] = set()
        for rule in self._rules:
            pairs = _apply_rule(df, rule)
            candidate_set.update(pairs)

        total = len(candidate_set)
        if total > _LARGE_PAIR_THRESHOLD:
            warnings.warn(
                f"Blocking produced {total:,} candidate pairs (> {_LARGE_PAIR_THRESHOLD:,}). "
                f"Consider adding tighter blocking rules to reduce comparison space.",
                UserWarning,
                stacklevel=3,
            )

        return sorted(candidate_set)


def _full_cartesian(df: pd.DataFrame) -> list[tuple[int, int]]:
    """Generate all (i, j) pairs where i < j from the DataFrame index."""
    indices = list(df.index)
    pairs: list[tuple[int, int]] = []
    for i, idx_a in enumerate(indices):
        for idx_b in indices[i + 1 :]:
            pairs.append((idx_a, idx_b))
    return pairs


def _apply_rule(df: pd.DataFrame, rule: BlockingRule) -> list[tuple[int, int]]:
    """Generate candidate pairs for a single blocking rule."""
    field = rule.field
    if field not in df.columns:
        # Silently skip rules for missing fields; MissingFieldError is raised
        # by RecordLinker.fit_predict before blocking is invoked.
        return []

    blocks: dict[Any, list[Any]] = defaultdict(list)

    for idx in df.index:
        raw_val = df.at[idx, field]
        key = _compute_key(raw_val, rule)
        if key is not None:
            blocks[key].append(idx)

    pairs: list[tuple[int, int]] = []
    for indices in blocks.values():
        if len(indices) < 2:
            continue
        for i, idx_a in enumerate(indices):
            for idx_b in indices[i + 1 :]:
                a, b = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
                pairs.append((a, b))

    return pairs


def _compute_key(val: Any, rule: BlockingRule) -> Any:
    """Compute the blocking key for a single value using the rule's method."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None

    str_val = str(val).strip()
    if not str_val:
        return None

    method = rule.method
    kwargs = rule.kwargs

    if method == "exact":
        return str_val

    if method == "first_n_chars":
        n: int = int(kwargs.get("n", 3))
        return str_val[:n].lower()

    if method == "soundex":
        try:
            return jellyfish.soundex(str_val)
        except Exception:
            return None

    if method == "metaphone":
        try:
            return jellyfish.metaphone(str_val)
        except Exception:
            return None

    if method == "ngram":
        n_gram: int = int(kwargs.get("n", 2))
        if len(str_val) < n_gram:
            return frozenset([str_val.lower()])
        grams = frozenset(
            str_val[i : i + n_gram].lower() for i in range(len(str_val) - n_gram + 1)
        )
        return grams

    # Should never reach here due to validation in Blocker.__init__
    return None  # pragma: no cover
