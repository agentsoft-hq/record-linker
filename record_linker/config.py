"""Configuration dataclasses for record-linker."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Literal


VALID_COMPARATORS: list[str] = [
    "jaro_winkler",
    "token_sort",
    "exact",
    "numeric",
    "date",
]

VALID_BLOCKING_METHODS: list[str] = [
    "exact",
    "first_n_chars",
    "soundex",
    "metaphone",
    "ngram",
]


@dataclass
class FieldConfig:
    """Configuration for a single field comparison.

    Parameters
    ----------
    name : str
        Column name in the DataFrame.
    comparator : Literal["jaro_winkler", "token_sort", "exact", "numeric", "date"]
        Comparison algorithm to use.
    weight : float
        Relative weight of this field in the overall confidence score.
        Weights are used as-is; the scoring formula divides by the sum of
        all weights, so only the relative ratios matter. Default: 1.0
    missing_score : float
        Score assigned when either record has a null/NaN value in this field.
        Must be in [0.0, 1.0]. Default: 0.0
    kwargs : dict[str, Any]
        Additional keyword arguments passed to the comparator function.
        For example, ``{"max_days": 30}`` for the ``date`` comparator or
        ``{"max_diff": 5}`` for the ``numeric`` comparator.

    Examples
    --------
    >>> FieldConfig("first_name", comparator="jaro_winkler", weight=2.0)
    FieldConfig(name='first_name', comparator='jaro_winkler', weight=2.0, ...)

    >>> FieldConfig(
    ...     "date_of_birth",
    ...     comparator="date",
    ...     weight=1.5,
    ...     missing_score=0.0,
    ...     kwargs={"max_days": 30},
    ... )
    """

    name: str
    comparator: Literal["jaro_winkler", "token_sort", "exact", "numeric", "date"]
    weight: float = 1.0
    missing_score: float = 0.0
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class BlockingRule:
    """A blocking rule that reduces the candidate pair space.

    Records are only compared if they share the same blocking key value
    for at least one blocking rule (OR logic across multiple rules).

    Parameters
    ----------
    field : str
        Column name to compute the blocking key from.
    method : Literal["exact", "first_n_chars", "soundex", "metaphone", "ngram"]
        How to compute the blocking key from the field value:

        - ``"exact"`` — use the raw field value as the key
        - ``"first_n_chars"`` — use the first N characters (kwarg: ``n``, default 3)
        - ``"soundex"`` — use the Soundex phonetic code
        - ``"metaphone"`` — use the Metaphone phonetic code
        - ``"ngram"`` — use a frozenset of character n-grams (kwarg: ``n``, default 2)

    kwargs : dict[str, Any]
        Method-specific keyword arguments.

    Examples
    --------
    >>> BlockingRule("last_name", method="soundex")
    BlockingRule(field='last_name', method='soundex', kwargs={})

    >>> BlockingRule("name", method="first_n_chars", kwargs={"n": 4})
    BlockingRule(field='name', method='first_n_chars', kwargs={'n': 4})
    """

    field: str
    method: Literal["exact", "first_n_chars", "soundex", "metaphone", "ngram"]
    kwargs: dict[str, Any] = field(default_factory=dict)
