from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from slotor.geometry import Pose, build_track
from slotor.geometry.pieces import centerline_radius_mm
from slotor.optimizers import BeamConfig, Problem, beam_search, generate_seeds
from slotor.softyroyal_seeds import (
    GUID_TO_SLUG,
    ConversionFailure,
    SeedLayout,
    _collapse_components,
    _RawPiece,
    build_seed_library,
    build_transition_prior,
    compatible_seed_solutions,
    convert_track,
    load_seed_library,
)
from slotor.validation import IncrementalValidator, Surface


def _oval(catalog):
    problem = Problem(
        catalog,
        {"curve_r1_60": 6, "straight_345": 4},
        Surface(2000.0, 1000.0),
    )
    return problem, generate_seeds(problem)[0]


def _softy_payload(solution) -> dict[str, object]:
    """Encode a Slotor loop in the center/rotation convention used by the downloaded JSON."""
    inverse = {}
    for guid, slug in GUID_TO_SLUG.items():
        # Prefer the actual standard-piece GUID over component GUIDs that temporarily reuse its
        # endpoint geometry during conversion.
        inverse.setdefault(slug, guid)
    track = build_track(solution.items)
    parts = []
    for placed, (piece, mirrored) in zip(track.pieces, solution.items, strict=True):
        if piece.category == "curve":
            radius = centerline_radius_mm(piece)
            half_turn = math.radians(piece.turn_angle_deg) / 2
            offset = radius * (1 - math.cos(half_turn))
        else:
            offset = 0.0
        side0 = placed.exit if mirrored and piece.category == "curve" else placed.entry
        side1 = placed.entry if mirrored and piece.category == "curve" else placed.exit
        rotation = math.atan2(side1.y - side0.y, side1.x - side0.x)
        midpoint = ((side0.x + side1.x) / 2, (side0.y + side1.y) / 2)
        x = midpoint[0] + offset * math.sin(rotation)
        y = midpoint[1] - offset * math.cos(rotation)
        parts.append({"guid": inverse[piece.slug], "x": x, "y": y, "r": math.degrees(rotation)})
    # A known visual border must not make the otherwise valid loop fail conversion.
    parts.append(
        {
            "guid": "572355ed-e23f-4ab4-949b-ba507dab1da9",
            "x": 10_000.0,
            "y": 10_000.0,
            "r": 0.0,
        }
    )
    return {"parts": parts, "floor": []}


def test_convert_track_reconstructs_and_fully_validates_a_cycle(catalog):
    problem, original = _oval(catalog)
    converted = convert_track("oval", _softy_payload(original), catalog)
    assert isinstance(converted, SeedLayout)
    assert converted.length_mm == pytest.approx(original.length_mm)
    assert dict(converted.inventory) == problem.inventory
    assert len(converted.items) == original.n_pieces


def test_convert_track_rejects_an_unsupported_piece(catalog):
    _, original = _oval(catalog)
    payload = _softy_payload(original)
    payload["parts"].append({"guid": "unknown-guid", "x": 0, "y": 0, "r": 0})
    converted = convert_track("bad", payload, catalog)
    assert converted == ConversionFailure("bad", "unsupported_guid:unknown-guid")


def test_library_deduplicates_and_supplies_valid_problem_seeds(catalog, tmp_path: Path):
    problem, original = _oval(catalog)
    tracks = tmp_path / "dataset" / "tracks"
    tracks.mkdir(parents=True)
    payload = _softy_payload(original)
    (tracks / "a.json").write_text(json.dumps(payload), encoding="utf-8")
    # JSON part order is irrelevant; topology reconstruction must produce the same canonical loop.
    payload["parts"] = list(reversed(payload["parts"]))
    (tracks / "b.json").write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "seeds.jsonl"

    report = build_seed_library(tmp_path / "dataset", output, catalog)
    assert (report.accepted, report.duplicates, report.rejected) == (1, 1, 0)
    layouts = load_seed_library(output)
    solutions = compatible_seed_solutions(problem, layouts)
    assert len(solutions) == 1
    assert solutions[0].validation.valid
    assert solutions[0].length_mm == pytest.approx(original.length_mm)


def test_beam_keeps_an_external_validated_incumbent(catalog):
    problem, initial = _oval(catalog)
    result = beam_search(
        problem,
        config=BeamConfig(max_expansions=0, use_seeds=False),
        initial=initial,
    )
    assert result.best is not None and result.best.slugs == initial.slugs
    assert result.history[0].length_mm == pytest.approx(initial.length_mm)


def test_remote_switch_components_are_collapsed_even_across_the_cycle_start(catalog):
    left_1 = _RawPiece("90d9246f-5810-40b8-931c-cefc64ea5e52", "straight_345", 0, 0, 0)
    left_2 = _RawPiece("b0bb4b7f-8ead-4c0f-9f95-13d023b8de78", "straight_345", 0, 0, 0)
    ordinary = _RawPiece("4187668d-ee71-440a-9bb2-6e400e017416", "straight_345", 0, 0, 0)
    collapsed = _collapse_components([(left_2, 0), (ordinary, 0), (left_1, 0)], catalog)
    assert not isinstance(collapsed, str)
    assert set(collapsed) == {("switch_left", False), ("straight_345", False)}


def test_remote_curved_switch_uses_the_curve_travel_direction(catalog):
    curve = _RawPiece("7e8bf69a-9963-4c96-818a-e2992b738915", "curve_r1_60", 0, 0, 0)
    straight = _RawPiece("90d9246f-5810-40b8-931c-cefc64ea5e52", "straight_345", 0, 0, 0)
    assert _collapse_components([(curve, 0), (straight, 0)], catalog) == [
        ("lane_curve_left_out_in", False)
    ]
    assert _collapse_components([(straight, 1), (curve, 1)], catalog) == [
        ("lane_curve_left_out_in", True)
    ]


def test_transition_prior_learns_cyclic_next_actions_in_both_directions(catalog):
    layout = SeedLayout(
        "training",
        (("straight_345", False), ("curve_r1_60", False), ("straight_115", False)),
        (("curve_r1_60", 1), ("straight_115", 1), ("straight_345", 1)),
        (1000.0, 1000.0),
        1000.0,
    )
    prior = build_transition_prior([layout], catalog)
    validator = IncrementalValidator(dict(layout.inventory), start=Pose(0.0, 0.0, 0.0, 0))
    assert not validator.add(catalog.get("straight_345"), False)
    scores = prior(validator)
    assert scores["curve_r1_60", False] > scores["curve_r4_15", False]
    # Reverse augmentation makes the opposite neighbour likely as well.
    assert scores["straight_115", False] > scores["curve_r4_15", False]
