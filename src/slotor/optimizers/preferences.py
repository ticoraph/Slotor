"""User-facing search preferences that never replace geometric validation."""

from __future__ import annotations

from collections.abc import Callable

from slotor.catalog.model import PieceType
from slotor.geometry import ToleranceConfig, local_geometry
from slotor.optimizers.problem import Solution


def validate_originality(value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("originality must be between 0 and 1")
    return value


def piece_length_mix(piece: PieceType, mirrored: bool, tol: ToleranceConfig) -> tuple[float, float]:
    """Return ``(straight_mm, curve_mm)`` from the piece's centerline segments."""
    straight = curve = 0.0
    for length, _turn, radius in local_geometry(piece, mirrored, tol).segments:
        if radius is None:
            straight += length
        else:
            curve += length
    return straight, curve


def originality_score(solution: Solution, originality: float) -> float:
    """Preference utility: neutral at 0.5, straight-only at 0, curve-only at 1."""
    originality = validate_originality(originality)
    straight = curve = 0.0
    for placed in solution.validation.track.pieces:  # type: ignore[union-attr]
        for length, _turn, radius in placed.geometry.segments:
            if radius is None:
                straight += length
            else:
                curve += length
    return (1.0 - originality) * straight + originality * curve


def curve_share(solution: Solution) -> float:
    """Share of validated centerline length that is curved, in ``[0, 1]``."""
    curve = 0.0
    for placed in solution.validation.track.pieces:  # type: ignore[union-attr]
        curve += sum(
            length for length, _turn, radius in placed.geometry.segments if radius is not None
        )
    return curve / solution.length_mm if solution.length_mm else 0.0


def piece_ranking_bonus(
    originality: float, tol: ToleranceConfig
) -> Callable[[PieceType, bool], float] | None:
    """Bonus added to Beam's length score; zero at the neutral midpoint.

    ``length + bonus`` equals twice the originality utility accumulated by the partial chain.
    This only ranks already-valid children and therefore cannot bypass the validator.
    """
    originality = validate_originality(originality)
    bias = 2.0 * originality - 1.0
    if abs(bias) <= 1e-12:
        return None

    def bonus(piece: PieceType, mirrored: bool) -> float:
        straight, curve = piece_length_mix(piece, mirrored, tol)
        return bias * (curve - straight)

    return bonus
