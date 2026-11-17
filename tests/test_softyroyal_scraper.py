from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from urllib.error import HTTPError

import pytest

from slotor.softyroyal_scraper import (
    PartSlotGeometry,
    SoftyroyalClient,
    SoftyroyalError,
    _parse_part_slot_geometry,
    is_closed_track,
    parse_search_page,
    scrape_tracks,
    validate_track_payload,
)


class Response(io.BytesIO):
    def __init__(self, payload: object):
        super().__init__(json.dumps(payload).encode())


def track(guid: str = "piece-guid") -> dict[str, object]:
    return {
        "parts": [{"guid": guid, "x": 10.0, "y": 20.0, "r": 30.0}],
        "floor": [{"seq": 0, "x": 0.0, "y": 0.0}],
    }


SINGLE_SLOT = {"piece-guid": PartSlotGeometry(((0.0, 0.0), (10.0, 0.0)))}


def square_track(*, closed: bool = True) -> dict[str, object]:
    parts = [
        {"guid": "piece-guid", "x": 0.0, "y": 0.0, "r": 0.0},
        {"guid": "piece-guid", "x": 10.0, "y": 0.0, "r": 90.0},
        {"guid": "piece-guid", "x": 10.0, "y": 10.0, "r": 180.0},
        {"guid": "piece-guid", "x": 0.0, "y": 10.0, "r": 270.0},
    ]
    return {"parts": parts if closed else parts[:-1], "floor": []}


def test_parse_search_page_validates_and_normalizes_numbers():
    page = parse_search_page(
        {
            "items": [{"id": "abc-123", "widthCm": 300, "lengthCm": 450.5}],
            "page": 1,
            "pageSize": 24,
            "total": 1,
        }
    )
    assert page.total == 1
    assert page.items[0].track_id == "abc-123"
    assert page.items[0].width_cm == 300.0

    with pytest.raises(SoftyroyalError, match="invalid id"):
        parse_search_page(
            {
                "items": [{"id": "../bad", "widthCm": 1, "lengthCm": 1}],
                "page": 1,
                "pageSize": 1,
                "total": 1,
            }
        )


def test_validate_track_payload_rejects_malformed_parts():
    assert validate_track_payload(track())["parts"]
    with pytest.raises(SoftyroyalError, match="part.r"):
        validate_track_payload(
            {
                "parts": [{"guid": "piece", "x": 0, "y": 0, "r": "zero"}],
                "floor": [],
            }
        )


def test_closed_track_pairs_all_slot_endpoints_in_one_component():
    assert is_closed_track(square_track(), SINGLE_SLOT, tolerance_mm=0.01)
    assert not is_closed_track(square_track(closed=False), SINGLE_SLOT, tolerance_mm=0.01)
    assert not is_closed_track(square_track(), {}, tolerance_mm=0.01)


def test_closed_track_tolerance_accepts_small_cumulative_gap():
    track_with_gap = square_track()
    track_with_gap["parts"][1]["x"] = 14.0
    assert is_closed_track(track_with_gap, SINGLE_SLOT, tolerance_mm=5.0)
    assert not is_closed_track(track_with_gap, SINGLE_SLOT, tolerance_mm=1.0)


def test_multiple_lanes_preserve_their_endpoint_pairs():
    geometry = _parse_part_slot_geometry(
        {
            "center": {"x": 0, "y": 0},
            "slots": [
                {"p1": {"x": -10, "y": -5}, "p2": {"x": 10, "y": -5}},
                {"p1": {"x": -10, "y": 5}, "p2": {"x": 10, "y": 5}},
            ],
        }
    )

    assert geometry.endpoints == (
        (-10.0, -5.0),
        (10.0, -5.0),
        (-10.0, 5.0),
        (10.0, 5.0),
    )


def test_closed_main_lane_allows_an_open_disconnected_branch():
    layout = square_track()
    layout["parts"].append({"guid": "piece-guid", "x": 100.0, "y": 100.0, "r": 0.0})

    assert is_closed_track(layout, SINGLE_SLOT, tolerance_mm=0.01)


def test_open_three_way_junction_is_not_a_closed_track():
    parts = [
        {"guid": "piece-guid", "x": 0.0, "y": 0.0, "r": 0.0},
        {"guid": "piece-guid", "x": 10.0, "y": 0.0, "r": 0.0},
        {"guid": "piece-guid", "x": 10.0, "y": 0.0, "r": 90.0},
    ]

    assert not is_closed_track({"parts": parts, "floor": []}, SINGLE_SLOT, tolerance_mm=0.01)


def test_client_uses_search_api_and_retries_rate_limit():
    requests = []
    sleeps = []

    def opener(request, timeout):
        requests.append((request, timeout))
        if len(requests) == 1:
            raise HTTPError(request.full_url, 429, "limited", {"Retry-After": "0.25"}, None)
        return Response(
            {
                "items": [{"id": "track1", "widthCm": 300, "lengthCm": 400}],
                "page": 2,
                "pageSize": 12,
                "total": 20,
            }
        )

    client = SoftyroyalClient(opener=opener, sleep=sleeps.append)
    page = client.search_tracks(max_length_cm=400, max_width_cm=300, page=2, page_size=12)

    assert page.items[0].track_id == "track1"
    assert sleeps == [0.25]
    assert "maxLengthCm=400" in requests[-1][0].full_url
    assert "maxWidthCm=300" in requests[-1][0].full_url
    assert requests[-1][0].get_header("User-agent").startswith("Slotor/")

    with pytest.raises(ValueError, match="1000 cm"):
        client.search_tracks(max_length_cm=1001, max_width_cm=300)
    with pytest.raises(ValueError, match="between 1 and 15"):
        client.search_tracks(max_length_cm=400, max_width_cm=300, page_size=16)


class FakeClient:
    api_url = "https://example.test/backend"

    def __init__(self):
        self.search_pages = []
        self.downloads = []

    def search_tracks(self, *, max_length_cm, max_width_cm, page, page_size):
        self.search_pages.append(page)
        return parse_search_page(
            {
                "items": [
                    {
                        "id": f"track-{(page - 1) * 2 + offset}",
                        "widthCm": max_width_cm,
                        "lengthCm": max_length_cm,
                    }
                    for offset in (1, 2)
                ],
                "page": page,
                "pageSize": 2,
                "total": 6,
            }
        )

    def get_track(self, track_id):
        self.downloads.append(track_id)
        return square_track(closed=track_id != "track-2")

    def get_preview(self, track_id):
        return b"png"


def test_scraper_paginates_writes_index_and_resumes(tmp_path: Path):
    client = FakeClient()
    first = scrape_tracks(
        client,
        tmp_path,
        max_length_cm=400,
        max_width_cm=300,
        limit=3,
        page_size=2,
        delay_s=0,
        part_geometries=SINGLE_SLOT,
    )
    assert first.saved == 3
    assert first.rejected_open == 1
    assert client.search_pages == [1, 2]
    assert json.loads((tmp_path / "tracks" / "track-1.json").read_text())["parts"]
    assert not (tmp_path / "tracks" / "track-2.json").exists()
    lines = (tmp_path / "index.jsonl").read_text().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["source"].endswith("/tracks/track-1")
    assert (tmp_path / "previews" / "track-1.png").read_bytes() == b"png"
    assert len((tmp_path / "rejected-open.jsonl").read_text().splitlines()) == 1
    assert json.loads((tmp_path / "state.json").read_text())["page"] == 3

    resumed = scrape_tracks(
        client,
        tmp_path,
        max_length_cm=400,
        max_width_cm=300,
        limit=4,
        page_size=2,
        delay_s=0,
        previews=True,
        part_geometries=SINGLE_SLOT,
    )
    assert resumed.saved == 1
    assert resumed.skipped == 0
    assert client.downloads == ["track-1", "track-2", "track-3", "track-4", "track-5"]
    assert (tmp_path / "previews" / "track-5.png").read_bytes() == b"png"


def test_scraper_rejects_corrupt_resume_index(tmp_path: Path):
    (tmp_path / "index.jsonl").write_text("not json\n")
    with pytest.raises(SoftyroyalError, match="malformed index line 1"):
        scrape_tracks(
            FakeClient(),
            tmp_path,
            max_length_cm=400,
            max_width_cm=300,
            limit=1,
            delay_s=0,
            part_geometries=SINGLE_SLOT,
        )


def test_resume_keeps_position_inside_a_partially_processed_page(tmp_path: Path):
    class OnePageClient(FakeClient):
        def search_tracks(self, *, max_length_cm, max_width_cm, page, page_size):
            self.search_pages.append(page)
            return parse_search_page(
                {
                    "items": [
                        {
                            "id": f"track-{offset}",
                            "widthCm": max_width_cm,
                            "lengthCm": max_length_cm,
                        }
                        for offset in (1, 3, 4)
                    ],
                    "page": 1,
                    "pageSize": 3,
                    "total": 3,
                }
            )

    client = OnePageClient()
    scrape_tracks(
        client,
        tmp_path,
        max_length_cm=400,
        max_width_cm=300,
        limit=3,
        max_candidates=2,
        page_size=3,
        delay_s=0,
        part_geometries=SINGLE_SLOT,
    )
    result = scrape_tracks(
        client,
        tmp_path,
        max_length_cm=400,
        max_width_cm=300,
        limit=3,
        max_candidates=1,
        page_size=3,
        delay_s=0,
        part_geometries=SINGLE_SLOT,
    )
    assert result.saved == 1
    assert client.downloads == ["track-1", "track-3", "track-4"]


def test_workers_fetch_tracks_concurrently_but_write_in_order(tmp_path: Path):
    barrier = threading.Barrier(4, timeout=2)

    class ParallelClient(FakeClient):
        def search_tracks(self, *, max_length_cm, max_width_cm, page, page_size):
            return parse_search_page(
                {
                    "items": [
                        {
                            "id": f"parallel-{offset}",
                            "widthCm": max_width_cm,
                            "lengthCm": max_length_cm,
                        }
                        for offset in range(4)
                    ],
                    "page": 1,
                    "pageSize": 4,
                    "total": 4,
                }
            )

        def get_track(self, track_id):
            barrier.wait()
            return track(track_id)

    result = scrape_tracks(
        ParallelClient(),
        tmp_path,
        max_length_cm=400,
        max_width_cm=300,
        limit=4,
        max_candidates=4,
        page_size=4,
        delay_s=0,
        previews=False,
        closed_only=False,
        workers=4,
    )
    assert result.saved == 4
    ids = [json.loads(line)["id"] for line in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert ids == ["parallel-0", "parallel-1", "parallel-2", "parallel-3"]
