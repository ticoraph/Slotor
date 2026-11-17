"""Problem and solution types shared by the optimizers, and the only way to build a Solution.

Optimizers search in free space (translation is free) and hand their layouts to ``finalize``,
which places them on the surface and runs the single validator (D6). Only a layout that passes
the full validator becomes a ``Solution``; nothing else ever scores (invariant 1).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from slotor.catalog.bridges import variants_of
from slotor.catalog.model import Catalog, PieceType
from slotor.geometry import Pose, ToleranceConfig, build_track
from slotor.geometry.pieces import GeometryError, has_geometry_model
from slotor.validation import Surface, ValidationResult, validate_layout
from slotor.validation.rules import make_body

# Standard pieces only: the fixed action table of the RL study is built on them (D28, D40).
SUPPORTED_CATEGORIES = ("straight", "curve")
# The whole layout may be turned by a quarter turn: it then fits the transposed surface.
_ORIENTATIONS_RAD = (0.0, math.pi / 2)


@dataclass(frozen=True)
class Problem:
    """Catalog + inventory + surface. Pieces that cannot be modelled are listed, never used."""

    catalog: Catalog
    inventory: Mapping[str, int]
    surface: Surface
    tol: ToleranceConfig = field(default_factory=ToleranceConfig)

    bridges: bool = False  # allow raised pieces and ramps (D29); otherwise flat only
    # Required consecutive full straight units. A standard 34.5 cm straight counts as one and
    # the three-section pit lane counts as three; crossing/lane-change pieces do not count.
    min_straight_elements: int = 0
    # Exact number of distinct ground branches crossed by every bridge. Per the hardware rule,
    # this is also the exact number of consecutive deck elements between climb and descent.
    bridge_crossings: int = 1

    def __post_init__(self) -> None:
        if not 1 <= self.bridge_crossings <= 3:
            raise ValueError("bridge_crossings must be between 1 and 3")

    @property
    def flat_usable(self) -> tuple[PieceType, ...]:
        """Verified pieces with a geometry model and stock, in a stable (slug) order."""
        pieces = []
        for slug in sorted(self.inventory):
            if self.inventory[slug] <= 0 or slug not in self.catalog:
                continue
            piece = self.catalog.get(slug)
            if piece.verified and has_geometry_model(piece):
                pieces.append(piece)
        return tuple(pieces)

    @property
    def usable(self) -> tuple[PieceType, ...]:
        """Placeable pieces: the flat ones, plus their level variants when bridges are allowed."""
        flat = self.flat_usable
        if not self.bridges:
            return flat
        extra = [v for piece in flat for v in variants_of(piece)]
        return tuple(sorted([*flat, *extra], key=lambda p: p.slug))

    def piece(self, slug: str) -> PieceType:
        """A catalog piece or one of its level variants (the latter only with bridges)."""
        if slug in self.catalog:
            return self.catalog.get(slug)
        for piece in self.usable:
            if piece.slug == slug:
                return piece
        raise KeyError(slug)

    @property
    def stock(self) -> dict[str, int]:
        """Inventory restricted to the usable pieces, by inventory key (variants share it)."""
        return {p.slug: self.inventory[p.slug] for p in self.flat_usable}

    @property
    def ignored(self) -> dict[str, int]:
        """Inventory the optimizers cannot use (no geometry model yet, or unverified)."""
        usable = {p.slug for p in self.flat_usable}
        return {
            s: n
            for s, n in sorted(self.inventory.items())
            if n > 0 and s not in usable and not s.startswith("@")
        }

    @property
    def inner_size_mm(self) -> tuple[float, float]:
        left, bottom, right, top = self.surface.bounds
        return right - left, top - bottom


@dataclass(frozen=True)
class Solution:
    items: tuple[tuple[PieceType, bool], ...]
    start: Pose
    validation: ValidationResult

    @property
    def length_mm(self) -> float:
        return self.validation.score_mm

    @property
    def n_pieces(self) -> int:
        return len(self.items)

    @property
    def slugs(self) -> tuple[tuple[str, bool], ...]:
        return tuple((piece.slug, mirrored) for piece, mirrored in self.items)


def fits(extent: tuple[float, float], inner: tuple[float, float]) -> bool:
    """Whether a free-space extent fits the inner surface, as is or turned a quarter turn."""
    (w, h), (iw, ih) = extent, inner
    return (w <= iw and h <= ih) or (h <= iw and w <= ih)


def straight_run_elements(items: Sequence[tuple[PieceType, bool]]) -> int:
    """Longest circular ground-level fast straight, in 34.5 cm element equivalents."""

    def units(piece: PieceType) -> int:
        if piece.level_in or piece.level_out:
            return 0
        if piece.slug == "straight_345":
            return 1
        if piece.slug == "pit_lane":
            return 3
        return 0

    values = [units(piece) for piece, _ in items]
    if not values:
        return 0
    if all(values):
        return sum(values)
    separator = values.index(0)
    best = current = 0
    for offset in range(1, len(values) + 1):
        value = values[(separator + offset) % len(values)]
        if value:
            current += value
            best = max(best, current)
        else:
            current = 0
    return best


def has_required_straight(problem: Problem, items: Sequence[tuple[PieceType, bool]]) -> bool:
    return straight_run_elements(items) >= problem.min_straight_elements


def _cyclic_groups(indices: set[int], size: int) -> list[tuple[int, ...]]:
    """Consecutive index groups on a closed loop."""
    if not indices:
        return []
    if len(indices) == size:
        return [tuple(range(size))]
    start = next(i for i in range(size) if i not in indices)
    groups: list[list[int]] = []
    current: list[int] = []
    for offset in range(1, size + 1):
        index = (start + offset) % size
        if index in indices:
            current.append(index)
        elif current:
            groups.append(current)
            current = []
    return [tuple(group) for group in groups]


def bridge_profiles(track, tol: ToleranceConfig) -> list[tuple[int, int]]:
    """For every bridge, return ``(deck elements, distinct ground branches crossed)``."""
    placed = track.pieces
    size = len(placed)
    deck_indices = {
        i for i, piece in enumerate(placed) if piece.entry.level == piece.exit.level == 3
    }
    decks = _cyclic_groups(deck_indices, size)
    if not decks:
        return []
    bodies = [make_body(piece, tol) for piece in placed]
    profiles: list[tuple[int, int]] = []
    for deck in decks:
        ground_hits: set[int] = set()
        for ground_index, ground in enumerate(placed):
            if ground.entry.level != 0 or ground.exit.level != 0:
                continue
            if any(
                not bodies[deck_index].shape.is_empty
                and not bodies[ground_index].shape.is_empty
                and bodies[deck_index].shape.intersection(bodies[ground_index].shape).area
                > tol.collision_area_mm2
                for deck_index in deck
            ):
                ground_hits.add(ground_index)
        profiles.append((len(deck), len(_cyclic_groups(ground_hits, size))))
    return profiles


def has_required_bridge_profile(problem: Problem, result: ValidationResult) -> bool:
    if result.track is None:
        return False
    profiles = bridge_profiles(result.track, problem.tol)
    return len(profiles) <= 3 and all(
        deck == crossings == problem.bridge_crossings for deck, crossings in profiles
    )


def finalize(
    problem: Problem, items: Sequence[tuple[PieceType, bool]], *, require_closed: bool = True
) -> Solution | None:
    """Place ``items`` on the surface and validate. ``None`` when no orientation is valid."""
    if not items or not has_required_straight(problem, items):
        return None
    inventory = dict(problem.inventory)
    left, bottom, _, _ = problem.surface.bounds
    for theta in _ORIENTATIONS_RAD:
        try:
            probe = build_track(items, start=Pose(0.0, 0.0, theta, 0), tol=problem.tol)
        except GeometryError:
            return None
        minx, miny, _, _ = probe.bounds
        start = Pose(left - minx, bottom - miny, theta, 0)
        result = validate_layout(
            items,
            inventory,
            surface=problem.surface,
            start=start,
            tol=problem.tol,
            require_closed=require_closed,
        )
        if result.valid and has_required_bridge_profile(problem, result):
            return Solution(tuple(items), start, result)
    return None


def make_solution(
    problem: Problem,
    items: Sequence[tuple[PieceType, bool]],
    start: Pose,
    *,
    require_closed: bool = True,
) -> Solution | None:
    """Validate an already placed layout (absolute ``start``) with the full validator."""
    if not items or not has_required_straight(problem, items):
        return None
    result = validate_layout(
        items,
        dict(problem.inventory),
        surface=problem.surface,
        start=start,
        tol=problem.tol,
        require_closed=require_closed,
    )
    return (
        Solution(tuple(items), start, result)
        if result.valid and has_required_bridge_profile(problem, result)
        else None
    )
