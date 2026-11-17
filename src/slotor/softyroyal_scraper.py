"""Download public track suggestions exposed by the Softyroyal search API.

The collector is deliberately bounded and resumable.  Track payloads are kept verbatim so they
can be converted independently later; searchable metadata is stored in a JSON Lines index.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path
from typing import BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

DEFAULT_API_URL = "https://softyroyal.de/backend"
SYSTEM_CONFIG_URL = "https://softyroyal.de/systems/config.json"
DEFAULT_OUTPUT_DIR = Path("outputs/softyroyal")
USER_AGENT = "Slotor/0.0.1 (+public track dataset collector)"


class SoftyroyalError(RuntimeError):
    """The remote API or one of its payloads was invalid."""


@dataclass(frozen=True, slots=True)
class TrackSummary:
    track_id: str
    width_cm: float
    length_cm: float


@dataclass(frozen=True, slots=True)
class SearchPage:
    items: tuple[TrackSummary, ...]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True, slots=True)
class ScrapeResult:
    saved: int
    skipped: int
    rejected_open: int
    failed: int
    examined: int
    available: int
    output_dir: Path


ResponseOpener = Callable[[Request, float], BinaryIO]
Sleep = Callable[[float], None]


@dataclass(frozen=True, slots=True)
class PartSlotGeometry:
    """Lane endpoints relative to the reference point used by search results.

    Endpoints are stored as consecutive ``(p1, p2)`` pairs, one pair per lane.
    """

    endpoints: tuple[tuple[float, float], ...]


def _open(request: Request, timeout: float) -> BinaryIO:
    return urlopen(request, timeout=timeout)  # noqa: S310 - fixed HTTPS API by default


class SoftyroyalClient:
    """Small read-only client for the endpoints used by "Find track suggestions"."""

    def __init__(
        self,
        *,
        api_url: str = DEFAULT_API_URL,
        timeout_s: float = 20.0,
        retries: int = 3,
        opener: ResponseOpener = _open,
        sleep: Sleep = time.sleep,
    ) -> None:
        if not api_url.startswith("https://"):
            raise ValueError("api_url must use HTTPS")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if retries < 0:
            raise ValueError("retries cannot be negative")
        self.api_url = api_url.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries
        self._opener = opener
        self._sleep = sleep

    def search_tracks(
        self,
        *,
        max_length_cm: float,
        max_width_cm: float,
        page: int = 1,
        page_size: int = 15,
    ) -> SearchPage:
        if not 0 < max_length_cm <= 1000 or not 0 < max_width_cm <= 1000:
            raise ValueError("track dimensions must be between 0 and 1000 cm")
        if page < 1:
            raise ValueError("page must be at least 1")
        if not 1 <= page_size <= 15:
            raise ValueError("page_size must be between 1 and 15")
        query = urlencode(
            {
                "maxLengthCm": _number(max_length_cm),
                "maxWidthCm": _number(max_width_cm),
                "page": page,
                "pageSize": page_size,
            }
        )
        payload = self._request_json(f"{self.api_url}/tracks?{query}")
        return parse_search_page(payload)

    def get_track(self, track_id: str) -> dict[str, object]:
        if not _valid_track_id(track_id):
            raise ValueError(f"invalid track id: {track_id!r}")
        payload = self._request_json(f"{self.api_url}/tracks/{track_id}")
        return validate_track_payload(payload)

    def get_preview(self, track_id: str) -> bytes:
        if not _valid_track_id(track_id):
            raise ValueError(f"invalid track id: {track_id!r}")
        return self._request(f"{self.api_url}/tracks/{track_id}/preview.png")

    def get_json(self, url: str) -> object:
        """Read an HTTPS JSON resource referenced by the official system configuration."""
        if urlparse(url).scheme != "https":
            raise SoftyroyalError("referenced system URL must use HTTPS")
        return self._request_json(url)

    def _request_json(self, url: str) -> object:
        data = self._request(url)
        try:
            return json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SoftyroyalError(f"invalid JSON returned by {url}") from exc

    def _request(self, url: str) -> bytes:
        request = Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
        for attempt in range(self.retries + 1):
            try:
                with self._opener(request, self.timeout_s) as response:
                    return response.read()
            except HTTPError as exc:
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if not retryable or attempt >= self.retries:
                    raise SoftyroyalError(f"HTTP {exc.code} for {url}") from exc
                self._sleep(_retry_delay(exc.headers, attempt))
            except (TimeoutError, URLError) as exc:
                if attempt >= self.retries:
                    raise SoftyroyalError(f"request failed for {url}: {exc}") from exc
                self._sleep(2**attempt)
        raise AssertionError("retry loop did not return or raise")


def parse_search_page(payload: object) -> SearchPage:
    if not isinstance(payload, Mapping):
        raise SoftyroyalError("search response must be an object")
    try:
        raw_items = payload["items"]
        page = _positive_int(payload["page"], "page")
        page_size = _positive_int(payload["pageSize"], "pageSize")
        total = _non_negative_int(payload["total"], "total")
    except KeyError as exc:
        raise SoftyroyalError(f"missing search field: {exc.args[0]}") from exc
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        raise SoftyroyalError("search items must be an array")
    items = []
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise SoftyroyalError("search item must be an object")
        track_id = raw.get("id")
        if not isinstance(track_id, str) or not _valid_track_id(track_id):
            raise SoftyroyalError("search item has an invalid id")
        items.append(
            TrackSummary(
                track_id,
                _finite_number(raw.get("widthCm"), "widthCm"),
                _finite_number(raw.get("lengthCm"), "lengthCm"),
            )
        )
    return SearchPage(tuple(items), page, page_size, total)


def validate_track_payload(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise SoftyroyalError("track response must be an object")
    parts = payload.get("parts")
    floor = payload.get("floor")
    if not isinstance(parts, list) or not parts:
        raise SoftyroyalError("track must contain a non-empty parts array")
    if not isinstance(floor, list):
        raise SoftyroyalError("track floor must be an array")
    for part in parts:
        if not isinstance(part, Mapping) or not isinstance(part.get("guid"), str):
            raise SoftyroyalError("track part must contain a guid")
        for field in ("x", "y", "r"):
            _finite_number(part.get(field), f"part.{field}")
    for point in floor:
        if not isinstance(point, Mapping):
            raise SoftyroyalError("floor point must be an object")
        _finite_number(point.get("x"), "floor.x")
        _finite_number(point.get("y"), "floor.y")
        _non_negative_int(point.get("seq"), "floor.seq")
    return payload


def load_part_slot_geometries(
    client: SoftyroyalClient,
    *,
    config_url: str = SYSTEM_CONFIG_URL,
) -> dict[str, PartSlotGeometry]:
    """Load slot endpoints from every system advertised by Softyroyal."""
    config = client.get_json(config_url)
    if not isinstance(config, Mapping) or not isinstance(config.get("available"), list):
        raise SoftyroyalError("invalid systems configuration")
    geometries: dict[str, PartSlotGeometry] = {}
    for entry in config["available"]:
        uri = entry.get("uri") if isinstance(entry, Mapping) else None
        if not isinstance(uri, str) or not _is_softyroyal_https_url(uri):
            raise SoftyroyalError("invalid system URL in configuration")
        system = _decode_system(client.get_json(uri))
        parts = system.get("parts")
        if not isinstance(parts, Mapping):
            raise SoftyroyalError("system payload is missing parts")
        for guid, raw_part in parts.items():
            if not isinstance(guid, str) or not isinstance(raw_part, Mapping):
                raise SoftyroyalError("invalid part in system payload")
            geometry = _parse_part_slot_geometry(raw_part)
            previous = geometries.get(guid)
            if previous is not None and previous != geometry:
                raise SoftyroyalError(f"conflicting system definitions for part {guid}")
            geometries[guid] = geometry
    if not geometries:
        raise SoftyroyalError("systems configuration contains no parts")
    return geometries


def is_closed_track(
    track: Mapping[str, object],
    geometries: Mapping[str, PartSlotGeometry],
    *,
    tolerance_mm: float = 5.0,
) -> bool:
    """Return whether at least one lane forms a closed cycle.

    Known accessories without slots are ignored.  Unknown pieces are rejected conservatively.
    Open pit-lane branches are allowed when the layout also contains a closed main circuit.
    This is a topology filter, not a replacement for Slotor's full collision validator.
    """
    if tolerance_mm <= 0:
        raise ValueError("tolerance_mm must be positive")
    parts = track.get("parts")
    if not isinstance(parts, list):
        return False
    endpoints: list[tuple[float, float, int]] = []
    for part_index, raw_part in enumerate(parts):
        if not isinstance(raw_part, Mapping):
            return False
        guid = raw_part.get("guid")
        geometry = geometries.get(guid) if isinstance(guid, str) else None
        if geometry is None:
            return False
        if not geometry.endpoints:
            continue
        try:
            x = _finite_number(raw_part.get("x"), "part.x")
            y = _finite_number(raw_part.get("y"), "part.y")
            angle = math.radians(_finite_number(raw_part.get("r"), "part.r"))
        except SoftyroyalError:
            return False
        cosine, sine = math.cos(angle), math.sin(angle)
        endpoints.extend(
            (
                x + local_x * cosine - local_y * sine,
                y + local_x * sine + local_y * cosine,
                part_index,
            )
            for local_x, local_y in geometry.endpoints
        )
    if not endpoints or len(endpoints) % 2:
        return False

    cells: dict[tuple[int, int], list[int]] = {}
    for index, (x, y, _) in enumerate(endpoints):
        cell = (math.floor(x / tolerance_mm), math.floor(y / tolerance_mm))
        cells.setdefault(cell, []).append(index)

    parent = list(range(len(endpoints)))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    tolerance_squared = tolerance_mm * tolerance_mm
    for index, (x, y, part_index) in enumerate(endpoints):
        cell_x, cell_y = math.floor(x / tolerance_mm), math.floor(y / tolerance_mm)
        for neighbour_x in range(cell_x - 1, cell_x + 2):
            for neighbour_y in range(cell_y - 1, cell_y + 2):
                for candidate in cells.get((neighbour_x, neighbour_y), ()):
                    other_x, other_y, other_part = endpoints[candidate]
                    if candidate == index or other_part == part_index:
                        continue
                    if (x - other_x) ** 2 + (y - other_y) ** 2 <= tolerance_squared:
                        parent[find(index)] = find(candidate)

    # Coincident endpoints form one junction; each slot is an edge between two junctions.
    # An edge joining two already-connected junctions closes a cycle, while a junction where
    # three endpoints meet does not count as a loop by itself.
    connected: dict[int, int] = {}

    def find_junction(node: int) -> int:
        connected.setdefault(node, node)
        while connected[node] != node:
            connected[node] = connected[connected[node]]
            node = connected[node]
        return node

    for first in range(0, len(endpoints), 2):
        left, right = find_junction(find(first)), find_junction(find(first + 1))
        if left == right:
            return True
        connected[left] = right
    return False


def scrape_tracks(
    client: SoftyroyalClient,
    output_dir: Path,
    *,
    max_length_cm: float,
    max_width_cm: float,
    limit: int = 100,
    page_size: int = 15,
    delay_s: float = 0.5,
    previews: bool = True,
    closed_only: bool = True,
    part_geometries: Mapping[str, PartSlotGeometry] | None = None,
    max_candidates: int | None = None,
    closure_tolerance_mm: float = 5.0,
    resume: bool = True,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
    sleep: Sleep = time.sleep,
) -> ScrapeResult:
    """Download up to ``limit`` unique tracks, resuming from an existing index."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if max_candidates is None:
        max_candidates = limit * 10
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")
    if not 0 < closure_tolerance_mm <= 50:
        raise ValueError("closure_tolerance_mm must be between 0 and 50")
    if delay_s < 0:
        raise ValueError("delay_s cannot be negative")
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    tracks_dir = output_dir / "tracks"
    previews_dir = output_dir / "previews"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    if previews:
        previews_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.jsonl"
    rejected_path = output_dir / "rejected-open.jsonl"
    state_path = output_dir / "state.json"
    known = _read_index_ids(index_path, require_closed=closed_only)
    rejected = _read_rejected_ids(rejected_path, closure_tolerance_mm)
    if closed_only and part_geometries is None:
        raise ValueError("part_geometries are required when closed_only is enabled")
    saved = skipped = rejected_open = failed = examined = 0
    available = 0
    query = {
        "maxLengthCm": max_length_cm,
        "maxWidthCm": max_width_cm,
        "pageSize": page_size,
        "closedOnly": closed_only,
        "closureToleranceMm": closure_tolerance_mm,
    }
    page_number, page_offset = _read_cursor(state_path, query) if resume else (1, 0)

    if previews:
        for track_id in sorted(known):
            target = previews_dir / f"{track_id}.png"
            if target.exists():
                continue
            try:
                _write_bytes_atomic(target, client.get_preview(track_id))
                if progress is not None:
                    progress(f"saved missing preview {track_id}")
            except (OSError, SoftyroyalError) as exc:
                failed += 1
                if progress is not None:
                    progress(f"failed preview {track_id}: {exc}")
            if delay_s:
                sleep(delay_s)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="softyroyal") as executor:
        while len(known) < limit and examined < max_candidates:
            page = client.search_tracks(
                max_length_cm=max_length_cm,
                max_width_cm=max_width_cm,
                page=page_number,
                page_size=page_size,
            )
            available = page.total
            if not page.items:
                break

            budget = min(max_candidates - examined, limit - len(known))
            futures: dict[int, Future[dict[str, object]]] = {}
            for item_index, summary in enumerate(page.items):
                if item_index < page_offset:
                    continue
                if summary.track_id in known or summary.track_id in rejected:
                    continue
                if len(futures) >= budget:
                    break
                futures[item_index] = executor.submit(client.get_track, summary.track_id)
                if delay_s and len(futures) < budget:
                    sleep(delay_s)

            page_completed = True
            for item_index, summary in enumerate(page.items):
                if item_index < page_offset:
                    continue
                if len(known) >= limit:
                    page_completed = False
                    break
                if summary.track_id in known or summary.track_id in rejected:
                    skipped += 1
                    _write_cursor(state_path, query, page_number, item_index + 1)
                    continue
                future = futures.get(item_index)
                if future is None:
                    page_completed = False
                    break
                examined += 1
                try:
                    track = future.result()
                    closed = (
                        is_closed_track(
                            track,
                            part_geometries,
                            tolerance_mm=closure_tolerance_mm,
                        )
                        if part_geometries is not None
                        else None
                    )
                    if closed_only and not closed:
                        rejected_open += 1
                        rejected.add(summary.track_id)
                        _append_json_line(
                            rejected_path,
                            {
                                "id": summary.track_id,
                                "closureToleranceMm": closure_tolerance_mm,
                                "retrievedAt": datetime.now(UTC).isoformat(),
                            },
                        )
                        if progress is not None:
                            progress(f"rejected open track {summary.track_id}")
                    else:
                        _write_json_atomic(tracks_dir / f"{summary.track_id}.json", track)
                        if previews:
                            _write_bytes_atomic(
                                previews_dir / f"{summary.track_id}.png",
                                client.get_preview(summary.track_id),
                            )
                        record = {
                            "id": summary.track_id,
                            "widthCm": summary.width_cm,
                            "lengthCm": summary.length_cm,
                            "parts": len(track["parts"]),
                            "closed": closed,
                            "closureToleranceMm": (
                                closure_tolerance_mm if closed is not None else None
                            ),
                            "source": f"{client.api_url}/tracks/{summary.track_id}",
                            "retrievedAt": datetime.now(UTC).isoformat(),
                        }
                        _append_json_line(index_path, record)
                        known.add(summary.track_id)
                        saved += 1
                        if progress is not None:
                            progress(f"saved {summary.track_id} ({len(known)}/{limit})")
                except (OSError, SoftyroyalError) as exc:
                    failed += 1
                    if progress is not None:
                        progress(f"failed {summary.track_id}: {exc}")
                _write_cursor(state_path, query, page_number, item_index + 1)
            if not page_completed:
                break
            if page.page * page.page_size >= page.total:
                break
            page_number += 1
            page_offset = 0
            _write_cursor(state_path, query, page_number, page_offset)
            if delay_s:
                sleep(delay_s)
    return ScrapeResult(saved, skipped, rejected_open, failed, examined, available, output_dir)


def _decode_system(payload: object) -> Mapping[str, object]:
    if not isinstance(payload, Mapping):
        raise SoftyroyalError("system response must be an object")
    encoded = payload.get("payload")
    if encoded is None:
        return payload
    if not isinstance(encoded, str):
        raise SoftyroyalError("invalid signed system payload")
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(padded))
    except (ValueError, json.JSONDecodeError) as exc:
        raise SoftyroyalError("invalid signed system payload") from exc
    if not isinstance(decoded, Mapping):
        raise SoftyroyalError("decoded system payload must be an object")
    return decoded


def _parse_part_slot_geometry(part: Mapping[str, object]) -> PartSlotGeometry:
    raw_center = part.get("center")
    if raw_center is None:
        raw_center = {"x": 0, "y": 0}
    center_x, center_y = _parse_point(raw_center, "center")
    slots = part.get("slots", [])
    if not isinstance(slots, list):
        raise SoftyroyalError("part slots must be an array")
    endpoints = []
    for slot in slots:
        if not isinstance(slot, Mapping):
            raise SoftyroyalError("slot must be an object")
        for field in ("p1", "p2"):
            point_x, point_y = _parse_point(slot.get(field), f"slot.{field}")
            endpoints.append((point_x - center_x, point_y - center_y))
    return PartSlotGeometry(tuple(endpoints))


def _parse_point(value: object, name: str) -> tuple[float, float]:
    if not isinstance(value, Mapping):
        raise SoftyroyalError(f"{name} must be an object")
    return (
        _finite_number(value.get("x"), f"{name}.x"),
        _finite_number(value.get("y"), f"{name}.y"),
    )


def _is_softyroyal_https_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme == "https" and parsed.hostname == "softyroyal.de"


def _read_index_ids(path: Path, *, require_closed: bool = False) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SoftyroyalError(f"malformed index line {number}: {exc}") from exc
        track_id = record.get("id") if isinstance(record, dict) else None
        if not isinstance(track_id, str) or not _valid_track_id(track_id):
            raise SoftyroyalError(f"invalid track id on index line {number}")
        if require_closed and record.get("closed") is not True:
            continue
        ids.add(track_id)
    return ids


def _read_rejected_ids(path: Path, tolerance_mm: float) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SoftyroyalError(f"malformed rejection line {number}: {exc}") from exc
        track_id = record.get("id") if isinstance(record, dict) else None
        if not isinstance(track_id, str) or not _valid_track_id(track_id):
            raise SoftyroyalError(f"invalid track id on rejection line {number}")
        if record.get("closureToleranceMm") == tolerance_mm:
            ids.add(track_id)
    return ids


def _read_cursor(path: Path, query: Mapping[str, object]) -> tuple[int, int]:
    if not path.exists():
        return 1, 0
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SoftyroyalError(f"malformed resume state: {exc}") from exc
    if not isinstance(state, Mapping) or state.get("query") != query:
        raise SoftyroyalError(
            "resume parameters differ; use --restart or choose another --output directory"
        )
    return (
        _positive_int(state.get("page"), "state.page"),
        _non_negative_int(state.get("offset"), "state.offset"),
    )


def _write_cursor(
    path: Path,
    query: Mapping[str, object],
    page: int,
    offset: int,
) -> None:
    _write_json_atomic(
        path,
        {
            "version": 1,
            "query": dict(query),
            "page": page,
            "offset": offset,
            "updatedAt": datetime.now(UTC).isoformat(),
        },
    )


def _write_json_atomic(path: Path, payload: object) -> None:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    _write_bytes_atomic(path, data)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _append_json_line(path: Path, payload: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def _valid_track_id(value: str) -> bool:
    return 1 <= len(value) <= 64 and all(char.isalnum() or char in "-_" for char in value)


def _number(value: float) -> str:
    number = _finite_number(value, "number")
    return str(int(number)) if number.is_integer() else str(number)


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SoftyroyalError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise SoftyroyalError(f"{name} must be finite")
    return number


def _positive_int(value: object, name: str) -> int:
    number = _non_negative_int(value, name)
    if number < 1:
        raise SoftyroyalError(f"{name} must be positive")
    return number


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SoftyroyalError(f"{name} must be a non-negative integer")
    return value


def _retry_delay(headers: Message | Mapping[str, str] | None, attempt: int) -> float:
    raw = headers.get("Retry-After") if headers is not None else None
    try:
        delay = float(raw) if raw is not None else 2**attempt
    except ValueError:
        delay = 2**attempt
    return max(0.0, min(delay, 60.0))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download a bounded, resumable sample of public Softyroyal track suggestions."
    )
    parser.add_argument("--max-length-cm", type=float, default=1000, help="maximum track width")
    parser.add_argument("--max-width-cm", type=float, default=1000, help="maximum track depth")
    parser.add_argument(
        "--limit", type=int, default=100, help="maximum total tracks in the dataset"
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        help="maximum plans inspected (default: 10 times --limit)",
    )
    parser.add_argument("--page-size", type=int, default=15, metavar="N", help="1 to 15")
    parser.add_argument("--delay", type=float, default=0.5, help="delay between API requests")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help="parallel track downloads, from 1 to 8 (recommended: 4)",
    )
    preview_group = parser.add_mutually_exclusive_group()
    preview_group.add_argument(
        "--previews",
        dest="previews",
        action="store_true",
        default=True,
        help="download preview PNG files for accepted tracks (default)",
    )
    preview_group.add_argument(
        "--no-previews",
        dest="previews",
        action="store_false",
        help="do not download preview PNG files",
    )
    parser.add_argument(
        "--allow-open",
        action="store_true",
        help="keep open tracks instead of rejecting them",
    )
    parser.add_argument(
        "--closure-tolerance-mm",
        type=float,
        default=5.0,
        help="maximum gap between matching lane endpoints (default: 5 mm)",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="restart listing from page 1 while keeping saved/rejected deduplication",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        client = SoftyroyalClient(timeout_s=args.timeout, retries=args.retries)
        geometries = None if args.allow_open else load_part_slot_geometries(client)
        result = scrape_tracks(
            client,
            args.output,
            max_length_cm=args.max_length_cm,
            max_width_cm=args.max_width_cm,
            limit=args.limit,
            page_size=args.page_size,
            delay_s=args.delay,
            previews=args.previews,
            closed_only=not args.allow_open,
            part_geometries=geometries,
            max_candidates=args.max_candidates,
            closure_tolerance_mm=args.closure_tolerance_mm,
            resume=not args.restart,
            workers=args.workers,
            progress=lambda message: print(message, file=sys.stderr),
        )
    except (OSError, SoftyroyalError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"saved={result.saved} skipped={result.skipped} open={result.rejected_open} "
        f"failed={result.failed} examined={result.examined} "
        f"available={result.available} output={result.output_dir}"
    )
    return 0 if result.failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
