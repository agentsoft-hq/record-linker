"""I/O helpers for record-linker.

Provides:
- CSV read/write convenience wrappers
- YAML and JSON config file loading
- Optional Parquet support (requires ``pyarrow``)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from typing import Union

import pandas as pd

from record_linker.config import BlockingRule
from record_linker.config import FieldConfig
from record_linker.config import VALID_BLOCKING_METHODS
from record_linker.config import VALID_COMPARATORS
from record_linker.exceptions import ConfigValidationError

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(path: PathLike) -> tuple[list[FieldConfig], list[BlockingRule]]:
    """Load ``FieldConfig`` and ``BlockingRule`` lists from a YAML or JSON file.

    Parameters
    ----------
    path : str | Path
        Path to a ``.yaml``, ``.yml``, or ``.json`` config file.

    Returns
    -------
    tuple[list[FieldConfig], list[BlockingRule]]
        Parsed field configurations and blocking rules.

    Raises
    ------
    ConfigValidationError
        If the file is missing required keys, has an invalid comparator
        name, or has an invalid blocking method.
    FileNotFoundError
        If the file does not exist.

    Examples
    --------
    >>> fields, blocking = load_config("dedup_config.yaml")
    >>> len(fields)
    4
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        raw = _load_yaml(path)
    elif suffix == ".json":
        raw = _load_json(path)
    else:
        raise ConfigValidationError(
            f"Unsupported config file format '{suffix}'. Use .yaml, .yml, or .json."
        )

    return _parse_config(raw)


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dict."""
    try:
        import yaml  # type: ignore[import]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PyYAML is required to load YAML config files. "
            "Install it with: pip install pyyaml"
        ) from exc

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ConfigValidationError(
            f"Config file '{path}' must contain a YAML mapping at the top level."
        )
    return data  # type: ignore[return-value]


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file and return its contents as a dict."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict):
        raise ConfigValidationError(
            f"Config file '{path}' must contain a JSON object at the top level."
        )
    return data  # type: ignore[return-value]


def _parse_config(raw: dict[str, Any]) -> tuple[list[FieldConfig], list[BlockingRule]]:
    """Parse a raw config dict into FieldConfig and BlockingRule lists."""
    if "fields" not in raw:
        raise ConfigValidationError("Config is missing required key 'fields'.")

    fields = _parse_fields(raw["fields"])
    blocking = _parse_blocking(raw.get("blocking", []))
    return fields, blocking


def _parse_fields(raw_fields: Any) -> list[FieldConfig]:
    """Parse the ``fields`` section of a config dict."""
    if not isinstance(raw_fields, list):
        raise ConfigValidationError("'fields' must be a list of field configurations.")

    configs: list[FieldConfig] = []
    for i, item in enumerate(raw_fields):
        if not isinstance(item, dict):
            raise ConfigValidationError(
                f"fields[{i}] must be a mapping, got {type(item).__name__}."
            )
        if "name" not in item:
            raise ConfigValidationError(f"fields[{i}] is missing required key 'name'.")
        if "comparator" not in item:
            raise ConfigValidationError(
                f"fields[{i}] ('{item.get('name')}') is missing required key 'comparator'."
            )

        comparator = item["comparator"]
        if comparator not in VALID_COMPARATORS:
            raise ConfigValidationError(
                f"Invalid comparator '{comparator}' in fields[{i}] ('{item.get('name')}'). "
                f"Valid comparators: {', '.join(VALID_COMPARATORS)}"
            )

        configs.append(
            FieldConfig(
                name=str(item["name"]),
                comparator=comparator,  # type: ignore[arg-type]
                weight=float(item.get("weight", 1.0)),
                missing_score=float(item.get("missing_score", 0.0)),
                kwargs=dict(item.get("kwargs", {})),
            )
        )

    return configs


def _parse_blocking(raw_blocking: Any) -> list[BlockingRule]:
    """Parse the ``blocking`` section of a config dict."""
    if not isinstance(raw_blocking, list):
        raise ConfigValidationError("'blocking' must be a list of blocking rule configurations.")

    rules: list[BlockingRule] = []
    for i, item in enumerate(raw_blocking):
        if not isinstance(item, dict):
            raise ConfigValidationError(
                f"blocking[{i}] must be a mapping, got {type(item).__name__}."
            )
        if "field" not in item:
            raise ConfigValidationError(f"blocking[{i}] is missing required key 'field'.")
        if "method" not in item:
            raise ConfigValidationError(
                f"blocking[{i}] ('{item.get('field')}') is missing required key 'method'."
            )

        method = item["method"]
        if method not in VALID_BLOCKING_METHODS:
            raise ConfigValidationError(
                f"Invalid blocking method '{method}' in blocking[{i}] "
                f"('{item.get('field')}'). "
                f"Valid methods: {', '.join(VALID_BLOCKING_METHODS)}"
            )

        rules.append(
            BlockingRule(
                field=str(item["field"]),
                method=method,  # type: ignore[arg-type]
                kwargs=dict(item.get("kwargs", {})),
            )
        )

    return rules


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


def read_csv(path: PathLike, encoding: str = "utf-8") -> pd.DataFrame:
    """Read a CSV file into a DataFrame.

    Parameters
    ----------
    path : str | Path
        Path to the CSV file.
    encoding : str
        File encoding. Default: ``"utf-8"``.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    return pd.read_csv(path, encoding=encoding)


def write_csv(df: pd.DataFrame, path: PathLike, encoding: str = "utf-8") -> None:
    """Write a DataFrame to a CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to write.
    path : str | Path
        Output path.
    encoding : str
        File encoding. Default: ``"utf-8"``.
    """
    df.to_csv(path, index=False, encoding=encoding)


# ---------------------------------------------------------------------------
# Optional Parquet helpers
# ---------------------------------------------------------------------------


def read_parquet(path: PathLike) -> pd.DataFrame:
    """Read a Parquet file into a DataFrame.

    Requires the ``pyarrow`` optional dependency.

    Parameters
    ----------
    path : str | Path
        Path to the Parquet file.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.

    Raises
    ------
    ImportError
        If ``pyarrow`` is not installed.
    """
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pyarrow is required for Parquet I/O. "
            "Install it with: pip install 'record-linker[parquet]'"
        ) from exc
    return pd.read_parquet(path)


def write_parquet(df: pd.DataFrame, path: PathLike) -> None:
    """Write a DataFrame to a Parquet file.

    Requires the ``pyarrow`` optional dependency.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to write.
    path : str | Path
        Output path.

    Raises
    ------
    ImportError
        If ``pyarrow`` is not installed.
    """
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pyarrow is required for Parquet I/O. "
            "Install it with: pip install 'record-linker[parquet]'"
        ) from exc
    df.to_parquet(path, index=False)
