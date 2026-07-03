"""Shared pytest fixtures for the record-linker test suite."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from record_linker.config import BlockingRule, FieldConfig


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "data"


# ---------------------------------------------------------------------------
# Small DataFrame fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def persons_df() -> pd.DataFrame:
    """A small DataFrame with known duplicate pairs for integration tests.

    Duplicate pairs (same entity, different spellings):
      - rows 0 & 1  : Alice Smith / Alic Smith  (typo in first name)
      - rows 2 & 3  : Bob Johnson / Rob Johnson  (different first name, same last)
      - rows 4 & 5  : Carol Williams / Carol Wiliams  (typo in last name)

    Singletons (no duplicates):
      - rows 6, 7, 8
    """
    return pd.DataFrame(
        {
            "first_name": [
                "Alice", "Alic", "Bob", "Rob",
                "Carol", "Carol", "David", "Eve", "Frank",
            ],
            "last_name": [
                "Smith", "Smith", "Johnson", "Johnson",
                "Williams", "Wiliams", "Brown", "Davis", "Miller",
            ],
            "date_of_birth": [
                "1990-03-15", "1990-03-15", "1985-07-22", "1985-07-22",
                "1978-11-01", "1978-11-01", "2000-01-10", "1995-06-30", "1988-12-25",
            ],
            "city": [
                "New York", "New York", "Chicago", "Chicago",
                "Los Angeles", "Los Angeles", "Houston", "Phoenix", "Philadelphia",
            ],
        }
    )


@pytest.fixture()
def persons_df_no_dupes() -> pd.DataFrame:
    """A DataFrame where every record is a distinct entity."""
    return pd.DataFrame(
        {
            "first_name": ["Alice", "Bob", "Carol", "David", "Eve"],
            "last_name": ["Smith", "Jones", "Williams", "Brown", "Davis"],
            "date_of_birth": [
                "1990-01-01", "1985-06-15", "1978-03-22",
                "2000-11-30", "1995-08-08",
            ],
            "city": ["New York", "Chicago", "Los Angeles", "Houston", "Phoenix"],
        }
    )


@pytest.fixture()
def empty_df() -> pd.DataFrame:
    """An empty DataFrame with the expected schema."""
    return pd.DataFrame(
        columns=["first_name", "last_name", "date_of_birth", "city"]
    )


@pytest.fixture()
def single_row_df() -> pd.DataFrame:
    """A DataFrame with exactly one row."""
    return pd.DataFrame(
        {
            "first_name": ["Alice"],
            "last_name": ["Smith"],
            "date_of_birth": ["1990-03-15"],
            "city": ["New York"],
        }
    )


@pytest.fixture()
def all_identical_df() -> pd.DataFrame:
    """A DataFrame where all rows are identical."""
    row = {
        "first_name": "Alice",
        "last_name": "Smith",
        "date_of_birth": "1990-03-15",
        "city": "New York",
    }
    return pd.DataFrame([row] * 5)


@pytest.fixture()
def null_fields_df() -> pd.DataFrame:
    """A DataFrame where all values in a field are null."""
    return pd.DataFrame(
        {
            "first_name": ["Alice", "Alic", "Bob"],
            "last_name": [None, None, None],
            "date_of_birth": ["1990-03-15", "1990-03-15", "1985-07-22"],
            "city": ["New York", "New York", "Chicago"],
        }
    )


@pytest.fixture()
def unicode_df() -> pd.DataFrame:
    """A DataFrame with Unicode names (Arabic, Chinese, Cyrillic)."""
    return pd.DataFrame(
        {
            "name": [
                "محمد علي",       # Arabic
                "محمد على",       # Arabic (variant spelling)
                "张伟",            # Chinese
                "张威",            # Chinese (similar)
                "Иван Петров",    # Cyrillic
                "Иван Петрoв",    # Cyrillic (variant)
            ],
            "city": [
                "Cairo", "Cairo",
                "Beijing", "Beijing",
                "Moscow", "Moscow",
            ],
        }
    )


@pytest.fixture()
def large_df() -> pd.DataFrame:
    """A 1000-row DataFrame for performance/smoke tests."""
    import numpy as np

    rng = np.random.default_rng(42)
    first_names = ["Alice", "Bob", "Carol", "David", "Eve", "Frank", "Grace", "Hank"]
    last_names = ["Smith", "Jones", "Williams", "Brown", "Davis", "Miller", "Wilson"]
    cities = ["New York", "Chicago", "Los Angeles", "Houston", "Phoenix"]

    n = 1000
    rows = {
        "first_name": [first_names[i % len(first_names)] for i in range(n)],
        "last_name": [last_names[i % len(last_names)] for i in range(n)],
        "date_of_birth": [
            f"{1970 + (i % 40)}-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}"
            for i in range(n)
        ],
        "city": [cities[i % len(cities)] for i in range(n)],
    }
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# FieldConfig fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def standard_fields() -> list[FieldConfig]:
    """Standard field configs used across most integration tests."""
    return [
        FieldConfig("first_name", comparator="jaro_winkler", weight=2.0),
        FieldConfig("last_name", comparator="token_sort", weight=2.0),
        FieldConfig("date_of_birth", comparator="date", weight=1.5, kwargs={"max_days": 30}),
        FieldConfig("city", comparator="exact", weight=1.0, missing_score=0.5),
    ]


@pytest.fixture()
def single_field_config() -> list[FieldConfig]:
    """A single-field config for simple scoring tests."""
    return [FieldConfig("first_name", comparator="jaro_winkler", weight=1.0)]


@pytest.fixture()
def name_field_config() -> list[FieldConfig]:
    """Config for the unicode/name-only DataFrame."""
    return [FieldConfig("name", comparator="jaro_winkler", weight=1.0)]


# ---------------------------------------------------------------------------
# BlockingRule fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def soundex_blocking() -> list[BlockingRule]:
    """Soundex blocking on last_name."""
    return [BlockingRule("last_name", method="soundex")]


@pytest.fixture()
def exact_blocking() -> list[BlockingRule]:
    """Exact blocking on city."""
    return [BlockingRule("city", method="exact")]


@pytest.fixture()
def first_n_chars_blocking() -> list[BlockingRule]:
    """First-3-chars blocking on last_name."""
    return [BlockingRule("last_name", method="first_n_chars", kwargs={"n": 3})]


# ---------------------------------------------------------------------------
# Data file paths
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_csv_path() -> Path:
    """Path to the sample persons CSV file."""
    return DATA_DIR / "sample_persons.csv"


@pytest.fixture()
def sample_config_path() -> Path:
    """Path to the sample YAML config file."""
    return DATA_DIR / "sample_config.yaml"
