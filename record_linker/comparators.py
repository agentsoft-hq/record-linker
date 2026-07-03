"""Comparator functions and registry for record-linker.

Each comparator is a callable with the signature::

    (val_a: object, val_b: object, **kwargs: Any) -> float

returning a similarity score in [0.0, 1.0].

Null handling is performed by the caller (``scoring.py``) before the
comparator is invoked, so comparators can assume non-null inputs.
"""

from __future__ import annotations

import warnings
from typing import Any
from typing import Callable

import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

ComparatorFn = Callable[..., float]


# ---------------------------------------------------------------------------
# Individual comparator functions
# ---------------------------------------------------------------------------


def compare_jaro_winkler(val_a: object, val_b: object, **kwargs: Any) -> float:
    """Compute Jaro-Winkler similarity between two strings.

    Uses ``rapidfuzz.distance.JaroWinkler.normalized_similarity``, which
    gives extra weight to matching prefixes. Best suited for personal names
    where the beginning of the string is most discriminative.

    Parameters
    ----------
    val_a : object
        First value (will be converted to ``str``).
    val_b : object
        Second value (will be converted to ``str``).
    **kwargs : Any
        Ignored; present for a uniform comparator signature.

    Returns
    -------
    float
        Similarity score in [0.0, 1.0]. Returns 1.0 for identical strings.

    Examples
    --------
    >>> compare_jaro_winkler("João", "Joao")
    0.9...
    >>> compare_jaro_winkler("Smith", "Smith")
    1.0
    """
    return float(JaroWinkler.normalized_similarity(str(val_a), str(val_b)))


def compare_token_sort(val_a: object, val_b: object, **kwargs: Any) -> float:
    """Compute token-sort ratio similarity between two strings.

    Uses ``rapidfuzz.fuzz.token_sort_ratio``, which sorts tokens
    alphabetically before comparing. This makes it order-insensitive,
    which is ideal for addresses and multi-word strings where word order
    may vary.

    Parameters
    ----------
    val_a : object
        First value (will be converted to ``str``).
    val_b : object
        Second value (will be converted to ``str``).
    **kwargs : Any
        Ignored; present for a uniform comparator signature.

    Returns
    -------
    float
        Similarity score in [0.0, 1.0].

    Examples
    --------
    >>> compare_token_sort("123 Main Street", "Main Street 123")
    1.0
    >>> compare_token_sort("123 Main St", "123 Main Street Apt 2")
    0.7...
    """
    return fuzz.token_sort_ratio(str(val_a), str(val_b)) / 100.0


def compare_exact(val_a: object, val_b: object, **kwargs: Any) -> float:
    """Return 1.0 if values are exactly equal, 0.0 otherwise.

    Performs a strict equality check after converting both values to
    strings. Best suited for identifiers, phone numbers, and codes where
    partial matches are not meaningful.

    Parameters
    ----------
    val_a : object
        First value.
    val_b : object
        Second value.
    **kwargs : Any
        Ignored; present for a uniform comparator signature.

    Returns
    -------
    float
        1.0 if ``str(val_a) == str(val_b)``, else 0.0.

    Examples
    --------
    >>> compare_exact("555-1234", "555-1234")
    1.0
    >>> compare_exact("555-1234", "555-5678")
    0.0
    """
    return 1.0 if str(val_a) == str(val_b) else 0.0


def compare_numeric(val_a: object, val_b: object, **kwargs: Any) -> float:
    """Compute normalised numeric similarity between two numbers.

    Uses the formula ``max(0, 1 - |a - b| / max_diff)``. When the
    absolute difference equals or exceeds ``max_diff``, the score is 0.0.

    Parameters
    ----------
    val_a : object
        First numeric value (int or float).
    val_b : object
        Second numeric value (int or float).
    max_diff : float
        Maximum difference that maps to a score of 0.0. Default: 10.
    **kwargs : Any
        Additional keyword arguments are ignored.

    Returns
    -------
    float
        Similarity score in [0.0, 1.0].

    Examples
    --------
    >>> compare_numeric(1990, 1991, max_diff=10)
    0.9
    >>> compare_numeric(1990, 2000, max_diff=10)
    0.0
    >>> compare_numeric(25.5, 25.5)
    1.0
    """
    max_diff: float = float(kwargs.get("max_diff", 10))
    if max_diff <= 0:
        return 1.0 if float(val_a) == float(val_b) else 0.0  # type: ignore[arg-type]
    diff = abs(float(val_a) - float(val_b))  # type: ignore[arg-type]
    return max(0.0, 1.0 - diff / max_diff)


def compare_date(val_a: object, val_b: object, **kwargs: Any) -> float:
    """Compute normalised date similarity based on the day-distance.

    Uses the formula ``max(0, 1 - days_between / max_days)``. Supports
    multiple date formats via ``pandas.to_datetime`` with ``dayfirst``
    heuristics. Falls back to ``0.0`` (not ``missing_score``) on parse
    failure and emits a ``UserWarning``.

    Parameters
    ----------
    val_a : object
        First date value (str, datetime, or date-like).
    val_b : object
        Second date value (str, datetime, or date-like).
    max_days : float
        Maximum day difference that maps to a score of 0.0. Default: 365.
    **kwargs : Any
        Additional keyword arguments are ignored.

    Returns
    -------
    float
        Similarity score in [0.0, 1.0].

    Examples
    --------
    >>> compare_date("2000-01-01", "2000-01-15", max_days=365)
    0.961...
    >>> compare_date("01/15/2000", "2000-01-15", max_days=365)
    1.0
    >>> compare_date("2000-01-01", "2001-01-01", max_days=365)
    0.0
    """
    max_days: float = float(kwargs.get("max_days", 365))

    date_a = _parse_date(val_a)
    date_b = _parse_date(val_b)

    if date_a is None or date_b is None:
        return 0.0

    days_between = abs((date_a - date_b).days)
    if max_days <= 0:
        return 1.0 if days_between == 0 else 0.0
    return max(0.0, 1.0 - days_between / max_days)


def _parse_date(val: object) -> pd.Timestamp | None:
    """Parse a date value into a ``pd.Timestamp``, or return ``None`` on failure."""
    if isinstance(val, pd.Timestamp):
        return val
    try:
        return pd.to_datetime(val, dayfirst=False, infer_datetime_format=True)
    except Exception:
        pass
    # Try dayfirst=True as a fallback (handles DD-MM-YYYY, DD/MM/YYYY)
    try:
        return pd.to_datetime(val, dayfirst=True, infer_datetime_format=True)
    except Exception:
        warnings.warn(
            f"Could not parse date value '{val}'. Falling back to missing_score.",
            UserWarning,
            stacklevel=4,
        )
        return None


# ---------------------------------------------------------------------------
# Comparator registry
# ---------------------------------------------------------------------------

COMPARATOR_REGISTRY: dict[str, ComparatorFn] = {
    "jaro_winkler": compare_jaro_winkler,
    "token_sort": compare_token_sort,
    "exact": compare_exact,
    "numeric": compare_numeric,
    "date": compare_date,
}


def get_comparator(name: str) -> ComparatorFn:
    """Look up a comparator function by name.

    Parameters
    ----------
    name : str
        The comparator name (e.g. ``"jaro_winkler"``).

    Returns
    -------
    ComparatorFn
        The corresponding comparator callable.

    Raises
    ------
    InvalidComparatorError
        If ``name`` is not a registered comparator.

    Examples
    --------
    >>> fn = get_comparator("exact")
    >>> fn("hello", "hello")
    1.0
    """
    from record_linker.exceptions import InvalidComparatorError

    if name not in COMPARATOR_REGISTRY:
        raise InvalidComparatorError(name, list(COMPARATOR_REGISTRY.keys()))
    return COMPARATOR_REGISTRY[name]
