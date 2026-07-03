"""Core RecordLinker class for probabilistic record deduplication."""

from __future__ import annotations

import warnings
from typing import Literal

import pandas as pd

from record_linker.blocking import Blocker
from record_linker.clustering import cluster_matches
from record_linker.clustering import ClusterMethod
from record_linker.comparators import get_comparator
from record_linker.config import BlockingRule
from record_linker.config import FieldConfig
from record_linker.exceptions import MissingFieldError
from record_linker.models import MatchResult
from record_linker.scoring import score_pair
from record_linker.scoring import score_pairs_batch


class RecordLinker:
    """Main entry point for probabilistic record deduplication.

    Parameters
    ----------
    fields : list[FieldConfig]
        Field comparison configurations with weights.
    blocking : list[BlockingRule] | None
        Blocking rules to reduce candidate pairs. If ``None``, uses a full
        cartesian product (only safe for small datasets, n < 500).
    threshold : float
        Minimum confidence score in [0.0, 1.0] to classify a pair as a
        match. Default: 0.7
    cluster_method : Literal["connected_components", "single_linkage"]
        Clustering algorithm for grouping matched pairs.
        Default: ``"connected_components"``

    Raises
    ------
    InvalidComparatorError
        If any ``FieldConfig`` uses an unknown comparator name.
    ValueError
        If ``threshold`` is not in [0.0, 1.0].

    Examples
    --------
    >>> import pandas as pd
    >>> from record_linker import RecordLinker, FieldConfig, BlockingRule
    >>> linker = RecordLinker(
    ...     fields=[FieldConfig("name", comparator="jaro_winkler", weight=1.0)],
    ...     blocking=[BlockingRule("name", method="first_n_chars", kwargs={"n": 3})],
    ...     threshold=0.7,
    ... )
    >>> df = pd.DataFrame({"name": ["Alice Smith", "Alice Smyth", "Bob Jones"]})
    >>> result = linker.fit_predict(df)
    >>> result["rl_cluster_id"].nunique()
    2
    """

    def __init__(
        self,
        fields: list[FieldConfig],
        blocking: list[BlockingRule] | None = None,
        threshold: float = 0.7,
        cluster_method: Literal["connected_components", "single_linkage"] = "connected_components",
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                f"threshold must be in [0.0, 1.0], got {threshold}"
            )

        # Validate all comparator names eagerly at construction time
        for fc in fields:
            get_comparator(fc.comparator)  # raises InvalidComparatorError if unknown

        self._fields = fields
        self._blocking = blocking
        self._threshold = threshold
        self._cluster_method: ClusterMethod = cluster_method

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deduplicate records within a single DataFrame.

        Validates fields, generates candidate pairs via blocking, scores
        each pair, clusters matched pairs, and returns the original
        DataFrame augmented with ``rl_cluster_id`` and ``rl_confidence``.

        Parameters
        ----------
        df : pd.DataFrame
            Input records. Must contain all field names referenced in
            ``fields``.

        Returns
        -------
        pd.DataFrame
            Original DataFrame with two additional columns:

            - ``rl_cluster_id`` (int): records sharing an ID are likely
              duplicates.
            - ``rl_confidence`` (float): mean pairwise confidence within
              the cluster; 1.0 for singleton clusters.

        Raises
        ------
        MissingFieldError
            If a configured field name is absent from the DataFrame.
        ValueError
            If threshold is not in [0.0, 1.0].

        Examples
        --------
        >>> result = linker.fit_predict(df)
        >>> result.columns.tolist()[-2:]
        ['rl_cluster_id', 'rl_confidence']
        """
        self._validate_fields(df)

        if len(df) == 0:
            out = df.copy()
            out["rl_cluster_id"] = pd.Series(dtype=int)
            out["rl_confidence"] = pd.Series(dtype=float)
            return out

        # Generate candidate pairs
        blocker = Blocker(self._blocking or [])
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            candidate_pairs = blocker.get_candidate_pairs(df)

        # Score all candidate pairs
        match_results = score_pairs_batch(
            candidate_pairs,
            df,
            self._fields,
            self._threshold,
        )

        # Cluster matched pairs
        all_indices = list(df.index)
        cluster_id_map, cluster_confidence_map = cluster_matches(
            match_results,
            all_indices,
            method=self._cluster_method,
        )

        out = df.copy()
        out["rl_cluster_id"] = [cluster_id_map[i] for i in df.index]
        out["rl_confidence"] = [cluster_confidence_map[i] for i in df.index]
        return out

    def get_pairs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return all candidate pairs with per-field scores and confidence.

        Does not perform clustering. Useful for inspecting and tuning the
        comparison step before committing to a threshold.

        Parameters
        ----------
        df : pd.DataFrame
            Input records. Must contain all field names referenced in
            ``fields``.

        Returns
        -------
        pd.DataFrame
            One row per candidate pair with columns:

            - ``idx_a``, ``idx_b``: record indices
            - ``<field>_score``: one column per configured field
            - ``confidence``: overall weighted confidence score
            - ``is_match``: bool, whether ``confidence >= threshold``

        Raises
        ------
        MissingFieldError
            If a configured field name is absent from the DataFrame.

        Examples
        --------
        >>> pairs_df = linker.get_pairs(df)
        >>> pairs_df.columns.tolist()
        ['idx_a', 'idx_b', 'name_score', 'confidence', 'is_match']
        """
        self._validate_fields(df)

        if len(df) == 0:
            cols = (
                ["idx_a", "idx_b"]
                + [f"{fc.name}_score" for fc in self._fields]
                + ["confidence", "is_match"]
            )
            return pd.DataFrame(columns=cols)

        blocker = Blocker(self._blocking or [])
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            candidate_pairs = blocker.get_candidate_pairs(df)

        match_results = score_pairs_batch(
            candidate_pairs,
            df,
            self._fields,
            self._threshold,
        )

        return _match_results_to_dataframe(match_results, self._fields)

    def compare_pair(
        self,
        record_a: pd.Series,  # type: ignore[type-arg]
        record_b: pd.Series,  # type: ignore[type-arg]
    ) -> MatchResult:
        """Compare two records and return a detailed MatchResult.

        Useful for debugging and auditing specific pairs without running
        the full pipeline.

        Parameters
        ----------
        record_a : pd.Series
            First record.
        record_b : pd.Series
            Second record.

        Returns
        -------
        MatchResult
            Detailed comparison result with per-field scores and overall
            confidence.

        Examples
        --------
        >>> result = linker.compare_pair(df.iloc[0], df.iloc[5])
        >>> print(result.explain())
        Field Scores for pair (0, 5):
          ...
        """
        idx_a = int(record_a.name) if record_a.name is not None else 0
        idx_b = int(record_b.name) if record_b.name is not None else 1
        return score_pair(idx_a, idx_b, record_a, record_b, self._fields, self._threshold)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_fields(self, df: pd.DataFrame) -> None:
        """Raise MissingFieldError if any configured field is absent."""
        available = list(df.columns)
        for fc in self._fields:
            if fc.name not in df.columns:
                raise MissingFieldError(fc.name, available)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _match_results_to_dataframe(
    results: list[MatchResult],
    fields: list[FieldConfig],
) -> pd.DataFrame:
    """Convert a list of MatchResult objects to a tidy DataFrame."""
    rows = []
    for mr in results:
        row: dict[str, object] = {"idx_a": mr.idx_a, "idx_b": mr.idx_b}
        for fs in mr.field_scores:
            row[f"{fs.field_name}_score"] = fs.score
        row["confidence"] = mr.confidence
        row["is_match"] = mr.is_match
        rows.append(row)

    if not rows:
        cols = (
            ["idx_a", "idx_b"]
            + [f"{fc.name}_score" for fc in fields]
            + ["confidence", "is_match"]
        )
        return pd.DataFrame(columns=cols)

    return pd.DataFrame(rows)
