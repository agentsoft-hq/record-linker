# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned
- Parquet I/O support via optional `pyarrow` dependency
- Record linkage across two DataFrames (A vs B, not just deduplication within A)
- Parallel pair comparison using `concurrent.futures`
- Additional blocking methods: `double_metaphone`, `nysiis`
- Additional comparators: `levenshtein`, `cosine` (TF-IDF)
- Interactive HTML explainability report

---

## [0.1.0] - 2024-01-15

### Added

#### Core Library
- `RecordLinker` class — main entry point for probabilistic record deduplication
  - `fit_predict(df)` — deduplicate a DataFrame; returns input with `rl_cluster_id` and `rl_confidence` columns
  - `get_pairs(df)` — return all candidate pairs with per-field scores and confidence, without clustering
  - `compare_pair(record_a, record_b)` — compare two records and return a detailed `MatchResult`
- `FieldConfig` dataclass — configure a single field comparison (name, comparator, weight, missing_score, kwargs)
- `BlockingRule` dataclass — configure a blocking rule (field, method, kwargs)
- `MatchResult` dataclass — holds comparison result with `confidence`, `is_match`, and `field_scores`
- `FieldScore` dataclass — holds per-field similarity score with field name, score, weight, and comparator name
- `MatchResult.explain()` — returns a human-readable breakdown of field scores for auditing

#### Blocking
- `Blocker` class with support for five blocking methods:
  - `exact` — block on exact field value
  - `first_n_chars` — block on first N characters (default: 3)
  - `soundex` — block on Soundex phonetic code (via `jellyfish`)
  - `metaphone` — block on Metaphone phonetic code (via `jellyfish`)
  - `ngram` — block on character n-gram set (default: n=2)
- OR-logic union of multiple blocking rules (pair is candidate if it matches any rule)
- Warning when blocking produces > 5 million candidate pairs
- `BlockingRequiredWarning` when no blocking rules are provided and DataFrame has > 500 rows

#### Comparators
- Five built-in comparators, each returning a score in `[0.0, 1.0]`:
  - `jaro_winkler` — Jaro-Winkler similarity via `rapidfuzz` (best for personal names)
  - `token_sort` — Token sort ratio via `rapidfuzz` (best for addresses and multi-word strings)
  - `exact` — Exact string equality (best for IDs, phone numbers, codes)
  - `numeric` — Normalised absolute difference (best for ages, years, counts); `max_diff` kwarg
  - `date` — Day-distance normalised by max_days; `max_days` kwarg (default: 365)
- Null/NaN handling: returns `FieldConfig.missing_score` when either value is missing
- Date comparator supports multiple formats: `YYYY-MM-DD`, `MM/DD/YYYY`, `DD-MM-YYYY`, `DD/MM/YYYY`, `YYYY/MM/DD`
- Date parsing failures fall back to `missing_score` with a `warnings.warn`

#### Scoring
- Weighted average confidence scoring: `Σ(score_i × weight_i) / Σ(weight_i)`
- Configurable match threshold (default: `0.7`); pairs at or above threshold classified as matches
- `ValueError` raised if threshold is outside `[0.0, 1.0]`

#### Clustering
- `connected_components` clustering (default) — union-find algorithm; transitive matches grouped together
- `single_linkage` clustering — greedy merge sorted by confidence descending; produces tighter clusters
- Cluster confidence = mean pairwise confidence of all pairs within the cluster
- Every record (including singletons) assigned a unique `rl_cluster_id`

#### I/O and Configuration
- `dedupe_dataframe(df, fields, blocking, threshold)` — one-shot convenience function
- `dedupe_csv(input_path, output_path, fields, blocking, threshold, encoding)` — CSV round-trip convenience function
- `load_config(path)` — load `FieldConfig` and `BlockingRule` lists from YAML or JSON config file
- `ConfigValidationError` raised on invalid config structure or unknown comparator/method names

#### CLI
- `record-linker dedupe` — deduplicate a CSV file with progress output
- `record-linker pairs` — output candidate pairs CSV without clustering
- `record-linker validate-config` — validate a YAML/JSON config file; exits 0 on success, 1 on error

#### Error Handling
- `RecordLinkerError` — base exception class
- `MissingFieldError` — raised when a configured field is absent from the DataFrame
- `InvalidComparatorError` — raised at `RecordLinker.__init__` time for unknown comparator names
- `ConfigValidationError` — raised when a config file has invalid structure or values

#### Developer Experience
- Full type annotations throughout; `mypy --strict` passes
- NumPy-style docstrings on all public classes and methods
- ≥ 80% test coverage via `pytest-cov`
- `ruff` linting and formatting configuration
- GitHub Actions CI workflow: runs `ruff`, `mypy`, and `pytest` on push to `main` and all PRs

### Dependencies
- `pandas >= 1.5`
- `rapidfuzz >= 3.0`
- `jellyfish >= 1.0`
- `numpy >= 1.23`
- `click >= 8.0`
- `pyyaml >= 6.0`
- Optional: `pyarrow >= 10.0` (for Parquet I/O)

---

[Unreleased]: https://github.com/record-linker/record-linker/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/record-linker/record-linker/releases/tag/v0.1.0
