"""Special pieces (D40): lane changes, narrow sections, pit lane, start line, Control Unit.

Their geometry is the footprint Track Architect displays (tests/test_ta_piece_bboxes.py checks the
boxes). These tests cover what the boxes do not: orientation, composition, collisions on the
overhang, the multi-section export labels and the optimizers actually placing the pieces.
"""

from __future__ import annotations

import copy
import math

import pytest
from shapely.ops import unary_union

from slotor.catalog import parse_ta_export
from slotor.catalog.bridges import variants_of
from slotor.catalog.inventory import InventoryParseError
from slotor.catalog.seed import SeedError, read_seed, validate_seed
from slotor.geometry import (
    Pose,
    ToleranceConfig,
    build_track,
    has_geometry_model,
    local_geometry,
    placements,
)
from slotor.optimizers import BeamConfig, Problem, beam_search
from slotor.validation import IssueCode, Surface, validate_layout

from .conftest import cached_catalog

TOL = ToleranceConfig()
STRAIGHT_SPECIALS = {
    "start_d132": 345.0,
    "lane_change_cross": 345.0,
    "lane_change_double": 690.0,
    "switch_left": 690.0,
    "switch_right": 690.0,
    "pit_lane": 1035.0,
    "narrow_left": 1380.0,
    "narrow_right": 1380.0,
    "control_unit": 345.0,
}
LANE_CURVES = (
    "lane_curve_left_in_out",
    "lane_curve_left_out_in",
    "lane_curve_right_in_out",
    "lane_curve_right_out_in",
)


@pytest.mark.parametrize(("slug", "length"), STRAIGHT_SPECIALS.items())
def test_straight_specials_are_whole_numbers_of_standard_sections(slug, length):
    piece = cached_catalog().get(slug)
    assert piece.verified and has_geometry_model(piece)
    geometry = local_geometry(piece, False, TOL)
    assert geometry.length_mm == length and geometry.turn_rad == 0.0
    assert (geometry.exit.x, geometry.exit.y, geometry.exit.theta) == (length, 0.0, 0.0)
    assert length % 345.0 == 0.0
    assert geometry.width_mm == 198.0  # rail width at both connectors


@pytest.mark.parametrize(("slug", "overhang"), [("pit_lane", 99.0), ("control_unit", 149.0)])
def test_overhang_is_on_the_left_and_moves_to_the_right_when_mirrored(slug, overhang):
    piece = cached_catalog().get(slug)
    assert placements(piece) == (False, True)
    left = local_geometry(piece, False, TOL).outline.bounds
    right = local_geometry(piece, True, TOL).outline.bounds
    assert (left[1], left[3]) == (-99.0, 99.0 + overhang)
    assert (right[1], right[3]) == (-99.0 - overhang, 99.0)


def test_symmetric_specials_have_a_single_placement():
    catalog = cached_catalog()
    for slug in ("start_d132", "lane_change_double", "narrow_left", "switch_left"):
        assert placements(catalog.get(slug)) == (False,)
    assert placements(catalog.get("straight_345")) == (False,)
    assert placements(catalog.get("curve_r1_60")) == (False, True)


@pytest.mark.parametrize("slug", LANE_CURVES)
@pytest.mark.parametrize("mirrored", [False, True])
def test_lane_changing_curve_is_a_straight_and_an_r1_60_curve_in_one_part(slug, mirrored):
    """Unmirrored it turns left, mirrored right; the hand decides which section comes first."""
    catalog = cached_catalog()
    piece = catalog.get(slug)
    straight, curve = (catalog.get("straight_345"), False), (catalog.get("curve_r1_60"), mirrored)
    straight_first = (piece.hand == "left") == (not mirrored)
    reference = build_track([straight, curve] if straight_first else [curve, straight])
    geometry = local_geometry(piece, mirrored, TOL)

    assert geometry.turn_rad == pytest.approx(math.radians(-60.0 if mirrored else 60.0))
    assert geometry.length_mm == pytest.approx(reference.length_mm)
    assert geometry.exit.x == pytest.approx(reference.exit_pose.x, abs=1e-9)
    assert geometry.exit.y == pytest.approx(reference.exit_pose.y, abs=1e-9)
    assert geometry.exit.theta == pytest.approx(reference.exit_pose.theta, abs=1e-12)
    body = unary_union([placed.outline for placed in reference.pieces])
    assert geometry.outline.symmetric_difference(body).area == pytest.approx(0.0, abs=1e-6)
    lanes = build_track([(piece, mirrored)])
    assert lanes.lane_length_mm(50.0) == pytest.approx(reference.lane_length_mm(50.0))


def test_a_left_hand_part_cannot_stand_in_for_a_right_hand_one():
    """Straight first then a right turn exists only as a right-hand part (or a reversed left)."""
    catalog = cached_catalog()
    left = local_geometry(catalog.get("lane_curve_left_in_out"), True, TOL)
    right = local_geometry(catalog.get("lane_curve_right_in_out"), True, TOL)
    assert left.turn_rad == right.turn_rad < 0
    assert left.segments[0][2] is not None  # the left-hand part starts with its curve
    assert right.segments[0][2] is None  # the right-hand part starts with its straight
    assert left.outline.symmetric_difference(right.outline).area > 1000.0


def test_special_pieces_are_never_raised_on_a_bridge():
    catalog = cached_catalog()
    for slug in (*STRAIGHT_SPECIALS, *LANE_CURVES):
        assert variants_of(catalog.get(slug)) == []


@pytest.mark.parametrize("slug", ["pit_lane", "control_unit"])
def test_the_overhang_collides_and_the_other_side_does_not(slug):
    """Five R1 60 degree left curves after the piece curl back onto its left side.

    The fifth curve only grazes the rail itself (three plain straights pass), so it is the
    overhang, and nothing else, that it hits; with the overhang on the right the layout is free.
    """
    catalog = cached_catalog()
    curls = [(catalog.get("curve_r1_60"), False)] * 5
    inventory = {slug: 1, "curve_r1_60": 5, "straight_345": 3}

    inside = validate_layout([(catalog.get(slug), False), *curls], inventory, require_closed=False)
    assert [issue.pieces for issue in inside.issues] == [(0, 5)]
    assert inside.codes == {IssueCode.COLLISION}
    outside = validate_layout([(catalog.get(slug), True), *curls], inventory, require_closed=False)
    assert outside.valid
    plain = [(catalog.get("straight_345"), False)] * 3
    assert validate_layout([*plain, *curls], inventory, require_closed=False).valid


def test_the_overhang_counts_in_the_surface_check():
    catalog = cached_catalog()
    items = [(catalog.get("control_unit"), False)]
    inventory = {"control_unit": 1}
    start = Pose(0.0, 99.0, 0.0, 0)
    tight = validate_layout(
        items, inventory, surface=Surface(345.0, 198.0), start=start, require_closed=False
    )
    assert IssueCode.OUT_OF_SURFACE in tight.codes
    roomy = validate_layout(
        items, inventory, surface=Surface(345.0, 347.0), start=start, require_closed=False
    )
    assert roomy.valid


# --- Track Architect export -------------------------------------------------------------------


def test_the_two_sections_of_a_double_lane_change_make_one_piece():
    text = "2x Double lane change (2)\n2x Double lane change (1)\n1x Control unit"
    assert parse_ta_export(text, cached_catalog()) == {"lane_change_double": 2, "control_unit": 1}


@pytest.mark.parametrize(
    "text",
    ["2x Double lane change (1)", "2x Double lane change (1)\n1x Double lane change (2)"],
)
def test_unpaired_sections_are_refused(text):
    with pytest.raises(InventoryParseError, match="go together"):
        parse_ta_export(text, cached_catalog())


# --- seed -------------------------------------------------------------------------------------


def test_a_verified_lane_changing_curve_needs_the_dimensions_of_its_curve():
    data = copy.deepcopy(read_seed()[0])
    piece = next(p for p in data["pieces"] if p["slug"] == "lane_curve_left_in_out")
    del piece["radius_mm"]
    with pytest.raises(SeedError, match="lacks radius_mm"):
        validate_seed(data)


def test_packs_of_special_pieces_list_their_content():
    packs = {pack.ref: dict(pack.items) for pack in cached_catalog().packs}
    assert packs["30347"] == {"lane_change_double": 1}
    assert packs["20517"] == {"lane_change_cross": 2}
    assert packs["30356"] == {"pit_lane": 1}
    assert packs["30362"] == {"lane_curve_left_in_out": 1}
    assert packs["30341"] == {} and packs["30373"] == {}  # single lane straight, chicane


# --- optimizers -------------------------------------------------------------------------------


def test_the_beam_places_special_pieces_in_a_valid_loop():
    catalog = cached_catalog()
    inventory = {"curve_r1_60": 6, "straight_345": 4, "lane_change_double": 1, "control_unit": 1}
    problem = Problem(catalog, inventory, Surface(2600.0, 1000.0))
    assert problem.ignored == {}
    best = beam_search(problem, seed=0, config=BeamConfig(width=60, max_expansions=15_000)).best
    assert best is not None
    used = {slug for slug, _ in best.slugs}
    assert used & {"lane_change_double", "control_unit"}
    curves = 6 * local_geometry(catalog.get("curve_r1_60"), False, TOL).length_mm
    # Two equal sides out of 4 x 345 + 690 + 345: 1035 each, against 690 with the straights alone.
    assert best.length_mm == pytest.approx(curves + 2 * 1035.0)
    check = validate_layout(
        best.items, inventory, surface=problem.surface, start=best.start, tol=problem.tol
    )
    assert check.valid, check.issues


def test_the_beam_closes_a_loop_through_lane_changing_curves_and_a_pit_lane():
    inventory = {
        "curve_r1_60": 8,
        "straight_345": 6,
        "pit_lane": 1,
        "lane_curve_left_in_out": 1,
        "lane_curve_right_in_out": 1,
        "narrow_left": 1,
        "start_d132": 1,
    }
    problem = Problem(cached_catalog(), inventory, Surface(3500.0, 2000.0))
    best = beam_search(problem, seed=0, config=BeamConfig(width=60, max_expansions=30_000)).best
    assert best is not None
    used = {slug for slug, _ in best.slugs}
    assert {"pit_lane", "lane_curve_left_in_out", "lane_curve_right_in_out"} <= used
    check = validate_layout(
        best.items, inventory, surface=problem.surface, start=best.start, tol=problem.tol
    )
    assert check.valid, check.issues
    assert check.track is not None and check.track.is_closed(problem.tol)
