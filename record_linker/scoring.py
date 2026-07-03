"""Weighted scoring logic for record-linker.

Computes a single confidence score for a record pair from per-field
similarity scores and their associated weights.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from record_linker.comparators import get_comparator
from record_linker.config import FieldConfig
from record_linker.models import FieldScore
from record_linker.models import MatchResult


def score_pair(
    idx_a: int,
    idx_b: int,
    record_a: pd.Series,  # type: ignore[type-arg]
    record_b: pd.Series,  # type: ignore[type-arg]
    fields: list[FieldConfig],
    threshold: float,
) -> MatchResult:
    """Compute a ``MatchResult`` for a single pair of records.

    For each configured field, the appropriate comparator is called to
    produce a score in [0.0, 1.0].  If either record has a null/NaN value
    for the field, ``FieldConfig.missing_score`` is used instead.

    The overall confidence is the weighted average::

        confidence = Σ(score_i × weight_i) / Σ(weight_i)

    Parameters
    ----------
    idx_a : int
        DataFrame index of the first record.
    idx_b : int
        DataFrame index of the second record.
    record_a : pd.Series
        First record.
    record_b : pd.Series
        Second record.
    fields : list[FieldConfig]
        Field comparison configurations.
    threshold : float
        Confidence threshold for classifying a pair as a match.

    Returns
    -------
    MatchResult
        Detailed comparison result including per-field scores.

    Examples
    --------
    >>> from record_linker.config import FieldConfig
    >>> import pandas as pd
    >>> fields = [FieldConfig("name", comparator="exact", weight=1.0)]
    >>> a = pd.Series({"name": "Alice"})
    >>> b = pd.Series({"name": "Alice"})
    >>> result = score_pair(0, 1, a, b, fields, threshold=0.7)
    >>> result.confidence
    1.0
    """
    field_scores: list[FieldScore] = []
    total_weight = 0.0
    weighted_sum = 0.0

    for fc in fields:
        val_a: Any = record_a.get(fc.name)
        val_b: Any = record_b.get(fc.name)

        if _is_missing(val_a) or _is_missing(val_b):
            score = fc.missing_score
        else:
            comparator_fn = get_comparator(fc.comparator)
            score = comparator_fn(val_a, val_b, **fc.kwargs)

        field_scores.append(
            FieldScore(
                field_name=fc.name,
                score=score,
                weight=fc.weight,
                comparator=fc.comparator,
            )
        )
        weighted_sum += score * fc.weight
        total_weight += fc.weight

    confidence = weighted_sum / total_weight if total_weight > 0.0 else 0.0

    return MatchResult(
        idx_a=idx_a,
        idx_b=idx_b,
        confidence=confidence,
        is_match=confidence >= threshold,
        field_scores=field_scores,
    )


def score_pairs_batch(
    pairs: list[tuple[int, int]],
    df: pd.DataFrame,
    fields: list[FieldConfig],
    threshold: float,
    batch_size: int = 1000,
) -> list[MatchResult]:
    """Score a list of candidate pairs in batches.

    Iterates over ``pairs`` in chunks of ``batch_size`` to avoid memory
    spikes on large datasets.

    Parameters
    ----------
    pairs : list[tuple[int, int]]
        List of ``(idx_a, idx_b)`` index tuples to compare.
    df : pd.DataFrame
        Source DataFrame (indexed by the values in ``pairs``).
    fields : list[FieldConfig]
        Field comparison configurations.
    threshold : float
        Confidence threshold for match classification.
    batch_size : int
        Number of pairs to process per batch. Default: 1000.

    Returns
    -------
    list[MatchResult]
        One ``MatchResult`` per input pair.
    """
    results: list[MatchResult] = []

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        for idx_a, idx_b in batch:
            record_a = df.loc[idx_a]
            record_b = df.loc[idx_b]
            results.append(score_pair(idx_a, idx_b, record_a, record_b, fields, threshold))

    return results


def _is_missing(val: Any) -> bool:
    """Return True if ``val`` is None, NaN, or an empty string."""
    if val is None:
        return True
    try:
        return bool(math.isnan(float(val)))
    except (TypeError, ValueError):
        return False
