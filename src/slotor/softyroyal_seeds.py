"""Convert downloaded Softyroyal layouts into validated Slotor seed sequences.

The preview PNG files are deliberately not used here: the track JSON contains exact piece poses.
Standard rails and the supported atomic special pieces are converted. Known border accessories
are ignored; any other GUID rejects the layout so a partial track can never be mistaken for a
valid seed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from slotor.catalog.model import Catalog
from slotor.geometry import build_track, has_geometry_model, placements
from slotor.geometry.pieces import centerline_radius_mm
from slotor.optimizers.problem import Problem, Solution, finalize, fits
from slotor.validation import IncrementalValidator, Surface

DEFAULT_DATASET_DIR = Path("outputs/softyroyal")
DEFAULT_LIBRARY_PATH = DEFAULT_DATASET_DIR / "seeds.jsonl"

# Stable identifiers from Softyroyal's public Carrera mapping. Multi-section pieces are only
# included when the component grouping can be reconstructed safely below.
GUID_TO_SLUG = {
    "4187668d-ee71-440a-9bb2-6e400e017416": "straight_345",
    "2d86d309-db83-4b6d-ab38-70bdb245a332": "straight_115",
    "13cc008b-a72f-457d-b9cb-a7fee76c2b1e": "straight_86_25",
    "e8ef2ee8-0e6b-4c09-93ef-81c3720daa97": "curve_r1_30",
    "cc253612-a0cb-4b17-b940-18460c337acb": "curve_r1_60",
    "14ad43ad-002c-4499-b5c4-56076614499d": "curve_r2_30",
    "21e4eb5b-c300-445b-b25f-7d57bd7465f3": "curve_r3_30",
    "c8ab5e58-e87f-4fb9-a71e-45687f44596e": "curve_r4_15",
    "6e7e4f2a-a8c6-40ed-b70c-a5441b257fc0": "control_unit",
    "888c36e0-3d78-482c-872c-7eee1259a90a": "start_d132",
    "ac005d84-95ec-4405-8380-78d185b75cdf": "lane_change_cross",
    # The double lane change is represented as two adjacent 34.5 cm components remotely and as
    # one atomic 69 cm piece in Slotor.  The traversal collapses the pair below.
    "114086b8-5cc0-431f-b965-f5c4b560e922": "straight_345",
    "3ace141b-8a0e-4b6a-a6e8-e0126d80904f": "straight_345",
    "90d9246f-5810-40b8-931c-cefc64ea5e52": "straight_345",
    "b0bb4b7f-8ead-4c0f-9f95-13d023b8de78": "straight_345",
    "ec739659-be97-4a2e-b88b-e424d611a204": "straight_345",
    "ea0e0253-433c-42a7-bf49-cb2016129d4e": "straight_345",
    # Curved switches reuse the R1/60 endpoint geometry and are paired with one straight switch
    # component below to form Slotor's atomic straight+curve piece.
    "7e8bf69a-9963-4c96-818a-e2992b738915": "curve_r1_60",
    "bf58af0b-92b3-4e09-ac74-e278fa3d91fd": "curve_r1_60",
    "34451ebe-f619-41a7-bd80-43c13cca7466": "curve_r1_60",
    "595c12af-49ba-4d6e-aa7d-ce3de949920f": "curve_r1_60",
}

_PAIR_TO_ATOMIC = {
    frozenset(
        {
            "114086b8-5cc0-431f-b965-f5c4b560e922",
            "3ace141b-8a0e-4b6a-a6e8-e0126d80904f",
        }
    ): "lane_change_double",
    frozenset(
        {
            "90d9246f-5810-40b8-931c-cefc64ea5e52",
            "b0bb4b7f-8ead-4c0f-9f95-13d023b8de78",
        }
    ): "switch_left",
    frozenset(
        {
            "ec739659-be97-4a2e-b88b-e424d611a204",
            "ea0e0253-433c-42a7-bf49-cb2016129d4e",
        }
    ): "switch_right",
    frozenset(
        {
            "7e8bf69a-9963-4c96-818a-e2992b738915",
            "90d9246f-5810-40b8-931c-cefc64ea5e52",
        }
    ): "lane_curve_left_out_in",
    frozenset(
        {
            "bf58af0b-92b3-4e09-ac74-e278fa3d91fd",
            "ec739659-be97-4a2e-b88b-e424d611a204",
        }
    ): "lane_curve_left_in_out",
    frozenset(
        {
            "34451ebe-f619-41a7-bd80-43c13cca7466",
            "90d9246f-5810-40b8-931c-cefc64ea5e52",
        }
    ): "lane_curve_right_in_out",
    frozenset(
        {
            "595c12af-49ba-4d6e-aa7d-ce3de949920f",
            "ec739659-be97-4a2e-b88b-e424d611a204",
        }
    ): "lane_curve_right_out_in",
}
_COMPONENT_GUIDS = frozenset(guid for pair in _PAIR_TO_ATOMIC for guid in pair)
_CURVED_SWITCH_GUIDS = frozenset(
    {
        "7e8bf69a-9963-4c96-818a-e2992b738915",
        "bf58af0b-92b3-4e09-ac74-e278fa3d91fd",
        "34451ebe-f619-41a7-bd80-43c13cca7466",
        "595c12af-49ba-4d6e-aa7d-ce3de949920f",
    }
)

# Borders have no lane slot and do not change the circuit.  They are known, not "unknown pieces".
IGNORED_ACCESSORY_GUIDS = frozenset(
    {
        "aa97e287-ce3c-4636-8961-1977a82dc130",  # curve R4 outer border
        "60e5dbe5-6b87-4a7b-82a3-ad40a0223760",  # curve R3 outer border
        "b18d7259-18f0-4a8d-98af-b28466d45b19",  # curve R2 outer border
        "3c6d71a2-baac-455a-843d-38cc15f4f74f",  # curve R1/60 outer border
        "973b8e2d-2396-4b50-a3e3-c1c870ccb00d",  # curve R1/30 outer border
        "922a48bb-adb1-4099-ae2d-dcb98f1774aa",  # curve R4 inner border
        "972c811c-9b04-46b4-9bb2-b995c79afcf0",  # curve R3 inner border
        "cd9ba0a6-a86a-4642-b3ad-6eeb873e34e1",  # curve R2 inner border
        "5834c549-9361-41fd-9b23-497f416ed222",  # curve R1/60 inner border
        "92e03903-9954-4455-b7dc-7bb92b135c9e",  # curve R1/30 inner border
        "572355ed-e23f-4ab4-949b-ba507dab1da9",  # full-straight border
        "98070b82-b131-499b-9fff-198e54db141f",  # 1/3-straight border
        "dd8ba261-6315-4147-9b06-7caca483dcdd",  # 1/4-straight border
        "b3fdc4cb-cef4-4b36-bbda-82875d6ee69d",  # right border end
        "3c887064-3041-4759-9205-39bf6ff34827",  # left border end
        "179fa6a1-4004-46e4-abf6-52d541c24c9c",  # pit-lane entry border
        "928b2b38-a861-43ae-a525-412388bd39aa",  # pit-lane exit border
    }
)


@dataclass(frozen=True, slots=True)
class SeedLayout:
    """One normalized, validated loop stored independently of a target inventory."""

    track_id: str
    items: tuple[tuple[str, bool], ...]
    inventory: tuple[tuple[str, int], ...]
    extent_mm: tuple[float, float]
    length_mm: float


@dataclass(frozen=True, slots=True)
class ConversionFailure:
    track_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class LibraryReport:
    examined: int
    accepted: int
    duplicates: int
    rejected: int
    reasons: tuple[tuple[str, int], ...]
    output_path: Path


@dataclass(frozen=True)
class TransitionPrior:
    """Smoothed cyclic action-transition model learned from validated corpus loops."""

    actions: tuple[tuple[str, bool], ...]
    unigram: Mapping[tuple[str, bool], int]
    transitions: Mapping[tuple[str, bool], Mapping[tuple[str, bool], int]]
    smoothing: float = 0.5

    def __call__(self, validator: IncrementalValidator) -> dict[tuple[str, bool], float]:
        previous = None
        if validator.items:
            piece, mirrored = validator.items[-1]
            previous = (piece.slug, mirrored)
        counts = self.transitions.get(previous, self.unigram) if previous else self.unigram
        total = sum(counts.values()) + self.smoothing * len(self.actions)
        return {
            action: math.log((counts.get(action, 0) + self.smoothing) / total)
            for action in self.actions
        }


@dataclass(frozen=True, slots=True)
class _RawPiece:
    guid: str
    slug: str
    x: float
    y: float
    rotation_rad: float


def convert_track(
    track_id: str,
    payload: object,
    catalog: Catalog,
    *,
    connection_tolerance_mm: float = 5.0,
) -> SeedLayout | ConversionFailure:
    """Convert one raw layout and accept it only after Slotor's full validation."""
    if connection_tolerance_mm <= 0:
        raise ValueError("connection_tolerance_mm must be positive")
    if not isinstance(payload, Mapping) or not isinstance(payload.get("parts"), list):
        return ConversionFailure(track_id, "malformed_track")

    pieces: list[_RawPiece] = []
    for raw in payload["parts"]:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("guid"), str):
            return ConversionFailure(track_id, "malformed_part")
        guid = raw["guid"]
        if guid in IGNORED_ACCESSORY_GUIDS:
            continue
        slug = GUID_TO_SLUG.get(guid)
        if slug is None:
            return ConversionFailure(track_id, f"unsupported_guid:{guid}")
        try:
            x = _number(raw.get("x"))
            y = _number(raw.get("y"))
            rotation = math.radians(_number(raw.get("r")))
        except (TypeError, ValueError):
            return ConversionFailure(track_id, "malformed_part")
        pieces.append(_RawPiece(guid, slug, x, y, rotation))

    if len(pieces) < 2:
        return ConversionFailure(track_id, "too_few_track_pieces")
    endpoints = [_world_endpoints(piece, catalog) for piece in pieces]
    connections: dict[tuple[int, int], tuple[int, int]] = {}
    tolerance_sq = connection_tolerance_mm * connection_tolerance_mm
    for index, pair in enumerate(endpoints):
        for side, point in enumerate(pair):
            matches = []
            for other_index, other_pair in enumerate(endpoints):
                if other_index == index:
                    continue
                for other_side, other in enumerate(other_pair):
                    distance_sq = (point[0] - other[0]) ** 2 + (point[1] - other[1]) ** 2
                    if distance_sq <= tolerance_sq:
                        matches.append((other_index, other_side))
            if len(matches) != 1:
                reason = "open_connector" if not matches else "ambiguous_connector"
                return ConversionFailure(track_id, reason)
            connections[index, side] = matches[0]

    traversed: list[tuple[_RawPiece, int]] = []
    visited: set[int] = set()
    index, entry_side = 0, 0
    for _ in pieces:
        if index in visited:
            return ConversionFailure(track_id, "multiple_cycles")
        visited.add(index)
        piece = pieces[index]
        traversed.append((piece, entry_side))
        index, entry_side = connections[index, 1 - entry_side]
    if (index, entry_side) != (0, 0) or len(visited) != len(pieces):
        return ConversionFailure(track_id, "not_one_closed_cycle")

    ordered = _collapse_components(traversed, catalog)
    if isinstance(ordered, str):
        return ConversionFailure(track_id, ordered)
    canonical = _canonical(ordered, catalog)
    materialized = [(catalog.get(slug), mirrored) for slug, mirrored in canonical]
    track = build_track(materialized)
    minx, miny, maxx, maxy = track.bounds
    extent = (maxx - minx, maxy - miny)
    inventory = Counter(slug for slug, _ in canonical)
    # ``finalize`` translates (and if useful rotates) the loop onto this tight neutral surface.
    problem = Problem(catalog, inventory, Surface(extent[0], extent[1]))
    solution = finalize(problem, materialized)
    if solution is None:
        return ConversionFailure(track_id, "full_validation_failed")
    return SeedLayout(
        track_id,
        canonical,
        tuple(sorted(inventory.items())),
        extent,
        solution.length_mm,
    )


def build_seed_library(
    dataset_dir: str | Path,
    output_path: str | Path,
    catalog: Catalog,
    *,
    connection_tolerance_mm: float = 5.0,
) -> LibraryReport:
    """Convert every downloaded track, de-duplicate sequences and atomically write JSON Lines."""
    dataset_dir = Path(dataset_dir)
    output_path = Path(output_path)
    tracks_dir = dataset_dir / "tracks"
    accepted: dict[tuple[tuple[str, bool], ...], SeedLayout] = {}
    reasons: Counter[str] = Counter()
    duplicates = examined = 0
    for path in sorted(tracks_dir.glob("*.json")):
        examined += 1
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            reasons["malformed_track"] += 1
            continue
        converted = convert_track(
            path.stem,
            payload,
            catalog,
            connection_tolerance_mm=connection_tolerance_mm,
        )
        if isinstance(converted, ConversionFailure):
            reasons[converted.reason] += 1
            continue
        if converted.items in accepted:
            duplicates += 1
            continue
        accepted[converted.items] = converted

    layouts = sorted(accepted.values(), key=lambda item: (-item.length_mm, item.track_id))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for layout in layouts:
            handle.write(json.dumps(_record(layout), separators=(",", ":")) + "\n")
    temporary.replace(output_path)
    return LibraryReport(
        examined,
        len(layouts),
        duplicates,
        sum(reasons.values()),
        tuple(sorted(reasons.items(), key=lambda item: (-item[1], item[0]))),
        output_path,
    )


def load_seed_library(path: str | Path) -> tuple[SeedLayout, ...]:
    """Load a generated library; malformed records fail loudly instead of being half-used."""
    layouts = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            layouts.append(_layout(raw))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"malformed seed library line {number}") from exc
    return tuple(layouts)


def compatible_seed_solutions(
    problem: Problem,
    layouts: Iterable[SeedLayout],
    *,
    limit: int | None = None,
) -> list[Solution]:
    """Materialize corpus loops supported by this inventory and validate them on its surface."""
    found: list[Solution] = []
    for layout in sorted(layouts, key=lambda item: (-item.length_mm, item.track_id)):
        required = dict(layout.inventory)
        if any(required[slug] > problem.inventory.get(slug, 0) for slug in required):
            continue
        if not fits(layout.extent_mm, problem.inner_size_mm):
            continue
        try:
            items = [(problem.piece(slug), mirrored) for slug, mirrored in layout.items]
        except KeyError:
            continue
        solution = finalize(problem, items)
        if solution is not None:
            found.append(solution)
            if limit is not None and len(found) >= limit:
                break
    return found


def build_transition_prior(
    layouts: Iterable[SeedLayout], catalog: Catalog, *, smoothing: float = 0.5
) -> TransitionPrior:
    """Learn next-piece probabilities from both travel directions of every valid loop."""
    if smoothing <= 0:
        raise ValueError("smoothing must be positive")
    actions = tuple(
        (piece.slug, mirrored)
        for piece in sorted(catalog.pieces, key=lambda item: item.slug)
        if piece.verified and has_geometry_model(piece)
        for mirrored in placements(piece)
    )
    unigram: Counter[tuple[str, bool]] = Counter()
    transitions: defaultdict[tuple[str, bool], Counter[tuple[str, bool]]] = defaultdict(Counter)
    for layout in layouts:
        for sequence in (layout.items, _reverse_items(layout.items, catalog)):
            for index, action in enumerate(sequence):
                following = sequence[(index + 1) % len(sequence)]
                unigram[action] += 1
                transitions[action][following] += 1
    transition_map = {key: dict(value) for key, value in transitions.items()}
    return TransitionPrior(actions, dict(unigram), transition_map, smoothing)


def _world_endpoints(piece: _RawPiece, catalog: Catalog):
    model = catalog.get(piece.slug)
    if model.category == "curve":
        radius = centerline_radius_mm(model)
        half_turn = math.radians(model.turn_angle_deg) / 2  # type: ignore[arg-type]
        half_chord = radius * math.sin(half_turn)
        offset = radius * (1 - math.cos(half_turn))
        local = ((-half_chord, offset), (half_chord, offset))
    else:
        half_length = model.length_mm / 2  # type: ignore[operator]
        local = ((-half_length, 0.0), (half_length, 0.0))
    cosine, sine = math.cos(piece.rotation_rad), math.sin(piece.rotation_rad)
    return tuple(
        (piece.x + x * cosine - y * sine, piece.y + x * sine + y * cosine) for x, y in local
    )


def _collapse_components(
    traversed: Sequence[tuple[_RawPiece, int]], catalog: Catalog
) -> list[tuple[str, bool]] | str:
    """Turn remote component pieces into Slotor's atomic catalog representation."""
    failure = "unpaired_component"
    for offset in range(len(traversed)):
        rotated = tuple(traversed[offset:]) + tuple(traversed[:offset])
        result = _collapse_linear(rotated, catalog)
        if not isinstance(result, str):
            return result
        failure = result
    return failure


def _collapse_linear(
    traversed: Sequence[tuple[_RawPiece, int]], catalog: Catalog
) -> list[tuple[str, bool]] | str:
    ordered: list[tuple[str, bool]] = []
    index = 0
    while index < len(traversed):
        piece, entry_side = traversed[index]
        if piece.guid in _COMPONENT_GUIDS:
            if index + 1 >= len(traversed):
                return "unpaired_component"
            other, _other_entry = traversed[(index + 1) % len(traversed)]
            atomic_slug = _PAIR_TO_ATOMIC.get(frozenset((piece.guid, other.guid)))
            if atomic_slug is None:
                return "unpaired_component"
            curved = next(
                (
                    (candidate, side)
                    for candidate, side in ((piece, entry_side), (other, _other_entry))
                    if candidate.guid in _CURVED_SWITCH_GUIDS
                ),
                None,
            )
            mirrored = curved is not None and curved[1] == 1
            ordered.append((atomic_slug, mirrored))
            index += 2
            continue
        model = catalog.get(piece.slug)
        mirrored = entry_side == 1 and (
            model.category == "curve" or model.overhang_mm is not None or model.hand is not None
        )
        ordered.append((piece.slug, mirrored))
        index += 1
    return ordered


def _canonical(items: Sequence[tuple[str, bool]], catalog: Catalog) -> tuple[tuple[str, bool], ...]:
    """Canonicalize cyclic start and travel direction for structural de-duplication."""
    forward = tuple(items)
    reverse = _reverse_items(items, catalog)
    variants = []
    for sequence in (forward, reverse):
        variants.extend(sequence[offset:] + sequence[:offset] for offset in range(len(sequence)))
    return min(variants)


def _reverse_items(
    items: Sequence[tuple[str, bool]], catalog: Catalog
) -> tuple[tuple[str, bool], ...]:
    reversed_items = []
    for slug, mirrored in reversed(items):
        piece = catalog.get(slug)
        reversible_side = (
            piece.category == "curve" or piece.overhang_mm is not None or piece.hand is not None
        )
        reversed_items.append((slug, not mirrored if reversible_side else mirrored))
    return tuple(reversed_items)


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError
    number = float(value)
    if not math.isfinite(number):
        raise ValueError
    return number


def _record(layout: SeedLayout) -> dict[str, object]:
    return {
        "version": 1,
        "id": layout.track_id,
        "items": [[slug, mirrored] for slug, mirrored in layout.items],
        "inventory": dict(layout.inventory),
        "extentMm": list(layout.extent_mm),
        "lengthMm": layout.length_mm,
    }


def _layout(raw: object) -> SeedLayout:
    if not isinstance(raw, Mapping) or raw.get("version") != 1:
        raise ValueError
    items_raw = raw["items"]
    inventory_raw = raw["inventory"]
    extent_raw = raw["extentMm"]
    if not isinstance(items_raw, list) or not isinstance(inventory_raw, Mapping):
        raise TypeError
    items = tuple((str(item[0]), bool(item[1])) for item in items_raw)
    inventory = tuple(sorted((str(slug), int(count)) for slug, count in inventory_raw.items()))
    extent = (float(extent_raw[0]), float(extent_raw[1]))
    return SeedLayout(str(raw["id"]), items, inventory, extent, float(raw["lengthMm"]))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert downloaded Softyroyal JSON tracks into validated Slotor seeds."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_LIBRARY_PATH)
    parser.add_argument("--tolerance-mm", type=float, default=5.0)
    args = parser.parse_args(argv)

    # Local import avoids making the library module depend on the application service at import.
    from slotor.service import default_catalog

    report = build_seed_library(
        args.dataset,
        args.out,
        default_catalog(),
        connection_tolerance_mm=args.tolerance_mm,
    )
    print(
        f"examined={report.examined} accepted={report.accepted} "
        f"duplicates={report.duplicates} rejected={report.rejected} -> {report.output_path}"
    )
    for reason, count in report.reasons:
        print(f"{count:4d}  {reason}")


if __name__ == "__main__":
    main()
