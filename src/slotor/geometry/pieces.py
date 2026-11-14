"""Local geometry of a catalog piece: connectors, centerline length and body outline.

Frame convention: the entry connector is the origin, heading ``+x``. A left-hand curve turns towards
``+y`` (counter-clockwise). The outline is the body of the rail only; borders are excluded (D20).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from shapely import affinity
from shapely.geometry import Polygon

from slotor.catalog.model import PieceType
from slotor.geometry.pose import Pose
from slotor.geometry.tolerance import ToleranceConfig

# Categories whose centerline is a straight line (D40): the body is the rail rectangle, widened on
# one side by ``overhang_mm`` when the piece has one.
STRAIGHT_LIKE = ("straight", "start", "lane_change", "switch", "control_unit")


class GeometryError(ValueError):
    """The piece cannot be placed: unknown dimension, unsupported kind or inconsistent data."""


class LevelMismatchError(GeometryError):
    """A piece's entry level differs from the level of the track end it is attached to."""


@dataclass(frozen=True, slots=True)
class LocalGeometry:
    slug: str
    kind: str  # "straight", "curve" or "special" (D40)
    entry: Pose
    exit: Pose
    length_mm: float  # centerline length
    turn_rad: float  # signed, positive = left
    centerline_radius_mm: float | None  # None for a straight
    width_mm: float  # rail width at the connectors (a body overhang is in the outline only)
    outline: Polygon
    # Centerline as ``(length_mm, signed turn_rad, radius_mm or None)`` runs, in travel order.
    segments: tuple[tuple[float, float, float | None], ...] = ()


def _require(piece: PieceType, *names: str) -> None:
    missing = [n for n in names if getattr(piece, n) is None]
    if missing:
        raise GeometryError(
            f"piece {piece.slug!r} lacks {', '.join(missing)}: refusing to guess (D5)"
        )


def centerline_radius_mm(piece: PieceType) -> float:
    """Centerline radius from the catalog radius and its reference line (D20, D22)."""
    _require(piece, "radius_mm", "width_mm", "radius_ref")
    half = piece.width_mm / 2  # type: ignore[operator]
    if piece.radius_ref == "outer_edge":
        return piece.radius_mm - half  # type: ignore[operator]
    if piece.radius_ref == "inner_edge":
        return piece.radius_mm + half  # type: ignore[operator]
    if piece.radius_ref == "centerline":
        return piece.radius_mm  # type: ignore[return-value]
    raise GeometryError(f"piece {piece.slug!r}: unsupported radius_ref {piece.radius_ref!r}")


def _arc_points(
    radius: float, start_angle: float, sweep: float, sagitta: float
) -> list[tuple[float, float]]:
    """Arc points about the origin, chord sagitta <= ``sagitta``, both ends included."""
    ratio = min(1.0, sagitta / radius)
    max_step = 2 * math.acos(1 - ratio) if ratio < 1 else math.pi
    n = max(1, math.ceil(abs(sweep) / max_step))
    return [
        (
            radius * math.cos(start_angle + sweep * i / n),
            radius * math.sin(start_angle + sweep * i / n),
        )
        for i in range(n + 1)
    ]


def has_geometry_model(piece: PieceType) -> bool:
    """Whether ``local_geometry`` knows this kind of piece (its dimensions may still be missing)."""
    return piece.category == "curve" or piece.category in STRAIGHT_LIKE


def placements(piece: PieceType) -> tuple[bool, ...]:
    """The distinct ``mirrored`` values worth trying for a piece.

    A curve turns left or right. A piece with an overhang carries it on the left or on the right
    of the travel direction (the same part turned end for end). A lane-changing curve is one rigid
    part: unmirrored it turns left, mirrored it turns right, and its ``hand`` decides whether the
    straight section is met first or last.
    """
    if piece.category == "curve":
        return (False, True) if piece.mirrorable else (False,)
    if piece.hand is not None or piece.overhang_mm is not None:
        return (False, True)
    return (False,)


def _straight_like(piece: PieceType, mirrored: bool) -> LocalGeometry:
    _require(piece, "length_mm", "width_mm")
    length, width = piece.length_mm, piece.width_mm  # type: ignore[assignment]
    left = right = width / 2
    if piece.overhang_mm is not None:
        if mirrored:
            right += piece.overhang_mm
        else:
            left += piece.overhang_mm
    outline = Polygon([(0, -right), (length, -right), (length, left), (0, left)])
    return LocalGeometry(
        piece.slug,
        "straight" if piece.category == "straight" else "special",
        Pose(0.0, 0.0, 0.0, piece.level_in),
        Pose(length, 0.0, 0.0, piece.level_out),
        length,
        0.0,
        None,
        width,
        outline,
        ((length, 0.0, None),),
    )


def _lane_changing_curve(piece: PieceType, mirrored: bool, tol: ToleranceConfig) -> LocalGeometry:
    """A straight section and a curve section sold as one rigid part (D40)."""
    _require(piece, "length_mm", "turn_angle_deg")
    if piece.hand not in ("left", "right"):
        raise GeometryError(f"piece {piece.slug!r}: unsupported hand {piece.hand!r}")
    rc = centerline_radius_mm(piece)
    length, width = piece.length_mm, piece.width_mm  # type: ignore[assignment]
    if rc - width / 2 <= 0:
        raise GeometryError(f"piece {piece.slug!r}: inner radius is not positive")
    turn = math.radians(piece.turn_angle_deg)  # type: ignore[arg-type]
    sign = -1.0 if mirrored else 1.0  # turn direction as travelled
    straight_first = (piece.hand == "left") == (not mirrored)
    # Build the part straight section first; travelled the other way it turns the opposite side.
    built = sign if straight_first else -sign
    start = -built * math.pi / 2
    outer = _arc_points(rc + width / 2, start, built * turn, tol.arc_sagitta_mm)
    inner = _arc_points(rc - width / 2, start, built * turn, tol.arc_sagitta_mm)
    ring = (
        [(0.0, -built * width / 2)]
        + [(length + x, y + built * rc) for x, y in outer]
        + [(length + x, y + built * rc) for x, y in reversed(inner)]
        + [(0.0, built * width / 2)]
    )
    outline = Polygon(ring)
    end = Pose(length + rc * math.sin(turn), built * rc * (1 - math.cos(turn)), built * turn)
    segments: tuple[tuple[float, float, float | None], ...] = (
        (length, 0.0, None),
        (rc * turn, sign * turn, rc),
    )
    if not straight_first:
        # Same part travelled from its curve end: express it in the frame of that end, reversed.
        outline = affinity.translate(outline, -end.x, -end.y)
        outline = affinity.rotate(outline, -(end.theta + math.pi), origin=(0, 0), use_radians=True)
        cos_t, sin_t = math.cos(-(end.theta + math.pi)), math.sin(-(end.theta + math.pi))
        dx, dy = -end.x, -end.y  # the straight end, seen from the curve end
        end = Pose(dx * cos_t - dy * sin_t, dx * sin_t + dy * cos_t, sign * turn)
        segments = segments[::-1]
    return LocalGeometry(
        piece.slug,
        "special",
        Pose(0.0, 0.0, 0.0, piece.level_in),
        Pose(end.x, end.y, sign * turn, piece.level_out),
        length + rc * turn,
        sign * turn,
        None,
        width,
        outline,
        segments,
    )


@lru_cache(maxsize=512)
def local_geometry(piece: PieceType, mirrored: bool, tol: ToleranceConfig) -> LocalGeometry:
    if piece.category in STRAIGHT_LIKE:
        if piece.hand is not None:
            return _lane_changing_curve(piece, mirrored, tol)
        return _straight_like(piece, mirrored)
    if piece.category == "curve":
        _require(piece, "turn_angle_deg")
        rc = centerline_radius_mm(piece)
        width = piece.width_mm  # type: ignore[assignment]
        if rc - width / 2 <= 0:
            raise GeometryError(f"piece {piece.slug!r}: inner radius is not positive")
        if mirrored and not piece.mirrorable:
            raise GeometryError(f"piece {piece.slug!r} cannot be mirrored")
        turn = math.radians(piece.turn_angle_deg)  # type: ignore[arg-type]
        sign = -1.0 if mirrored else 1.0
        sweep = sign * turn
        # Left turn: centre at (0, rc); the entry point is at angle -pi/2 seen from the centre.
        centre_y = sign * rc
        start = -sign * math.pi / 2
        outer = _arc_points(rc + width / 2, start, sweep, tol.arc_sagitta_mm)
        inner = _arc_points(rc - width / 2, start, sweep, tol.arc_sagitta_mm)
        ring = [(x, y + centre_y) for x, y in outer] + [
            (x, y + centre_y) for x, y in reversed(inner)
        ]
        exit_pose = Pose(
            rc * math.sin(turn),
            sign * rc * (1 - math.cos(turn)),
            sweep,
            piece.level_out,
        )
        return LocalGeometry(
            piece.slug,
            "curve",
            Pose(0.0, 0.0, 0.0, piece.level_in),
            exit_pose,
            rc * turn,
            sweep,
            rc,
            width,
            Polygon(ring),
            ((rc * turn, sweep, rc),),
        )
    raise GeometryError(
        f"piece {piece.slug!r} (category {piece.category!r}) has no geometry model yet"
    )
