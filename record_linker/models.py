"""Result dataclasses for record-linker."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FieldScore:
    """Similarity score for a single field comparison.

    Parameters
    ----------
    field_name : str
        The name of the compared field.
    score : float
        Similarity score in [0.0, 1.0].
    weight : float
        The weight assigned to this field in the overall confidence score.
    comparator : str
        The name of the comparator used (e.g. ``"jaro_winkler"``).

    Examples
    --------
    >>> FieldScore(field_name="name", score=0.94, weight=2.0, comparator="jaro_winkler")
    FieldScore(field_name='name', score=0.94, weight=2.0, comparator='jaro_winkler')
    """

    field_name: str
    score: float
    weight: float
    comparator: str


@dataclass
class MatchResult:
    """Result of comparing two records.

    Parameters
    ----------
    idx_a : int
        Index of the first record in the source DataFrame.
    idx_b : int
        Index of the second record in the source DataFrame.
    confidence : float
        Weighted average of all field scores. In [0.0, 1.0].
    is_match : bool
        Whether ``confidence >= threshold``.
    field_scores : list[FieldScore]
        Per-field similarity breakdown.

    Examples
    --------
    >>> result = MatchResult(
    ...     idx_a=0,
    ...     idx_b=5,
    ...     confidence=0.88,
    ...     is_match=True,
    ...     field_scores=[
    ...         FieldScore("name", 0.94, 3.0, "jaro_winkler"),
    ...         FieldScore("address", 0.71, 1.5, "token_sort"),
    ...     ],
    ... )
    >>> print(result.explain())
    """

    idx_a: int
    idx_b: int
    confidence: float
    is_match: bool
    field_scores: list[FieldScore]

    def explain(self) -> str:
        """Return a human-readable breakdown of field scores.

        Returns
        -------
        str
            A formatted multi-line string showing each field's comparator,
            score, and weight, followed by the overall confidence and
            match/non-match verdict.

        Examples
        --------
        >>> result.explain()
        'Field Scores for pair (0, 5):\\n  name        [jaro_winkler] ...'
        """
        lines: list[str] = [f"Field Scores for pair ({self.idx_a}, {self.idx_b}):"]
        for fs in self.field_scores:
            lines.append(
                f"  {fs.field_name:<15} [{fs.comparator:<13}] "
                f"score={fs.score:.4f}  weight={fs.weight}"
            )
        verdict = "MATCH" if self.is_match else "NO MATCH"
        lines.append(f"Overall confidence: {self.confidence:.4f} \u2192 {verdict}")
        return "\n".join(lines)
