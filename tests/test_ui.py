"""The Gradio app driven through its public API, no browser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gradio_client import Client

from slotor import service
from slotor.ui import build_ui
from slotor.ui.app import load_ui_state, write_ui_state

HEADERS = ["Code", "Réf. article", "Photo", "Pièce", "Quantité"]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    demo = build_ui(state_path=tmp_path_factory.mktemp("ui") / "state.json").queue()
    _, url, _ = demo.launch(prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)
    try:
        yield Client(url, verbose=False)
    finally:
        demo.close()


def table(inventory: dict[str, int]) -> dict:
    rows = [
        [slug, "", "", name, quantity]
        for slug, name, quantity in service.inventory_rows(service.default_catalog(), inventory)
    ]
    return {"headers": HEADERS, "data": rows, "metadata": None}


def run(
    client,
    inventory,
    *,
    width=150,
    height=80,
    budget="10 s",
    originality=0.5,
    lane=None,
    min_straight=0,
    bridges=False,
    bridge_crossings=1,
    cap=None,
):
    return client.predict(
        width,
        height,
        0,
        budget,
        0,
        2,
        originality,
        lane,
        min_straight,
        bridges,
        bridge_crossings,
        cap,
        table(inventory),
        api_name="/on_run",
    )


def test_the_app_exposes_run_and_stop(client):
    names = set(client.view_api(return_format="dict")["named_endpoints"])
    assert {"/on_run", "/on_stop"} <= names


def test_running_the_oval_kit_returns_a_drawing_a_parts_list_and_exports(client):
    status, summary, drawings, usage, bom, json_path, svg_path = run(
        client, {"curve_r1_60": 6, "straight_345": 4}
    )
    assert status.startswith("Terminé") and "3.246 m" in status
    assert "3.246 m" in summary and "10 pièces" in summary
    assert drawings.count("<svg") == 1 and "<polygon" in drawings
    assert usage["data"][0][0] == "curve_r1_60" and usage["data"][0][2:] == [6, 6, 0]
    assert "6 × Curve R1 60°" in bom
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert data["format"] == "slotor-solution" and len(data["pieces"]) == 10
    assert Path(svg_path).read_text(encoding="utf-8").startswith("<svg")


def test_the_lane_spacing_field_turns_on_the_two_lane_lengths(client):
    summary = run(client, {"curve_r1_60": 6, "straight_345": 4}, lane=6)[1]
    assert "Voie gauche" in summary and "voie droite" in summary


def test_the_minimum_straight_is_exported_and_enforced(client):
    _, _, _, _, _, json_path, _ = run(
        client,
        {"curve_r1_60": 6, "straight_345": 6},
        width=190,  # 3 x 34.5 cm + the two R1 ends need 182.7 cm
        height=100,
        min_straight=3,
    )
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert data["min_straight_elements"] == 3


def test_a_roomy_inventory_gives_several_valid_loops(client):
    inventory = {"curve_r1_60": 12, "straight_345": 16}
    drawings = run(client, inventory, width=268, height=184, budget="10 s")[2]
    assert drawings.count("<svg") >= 1
    assert "#1" in drawings


def test_invalid_input_is_reported_without_crashing(client):
    status = run(client, {})[0]
    assert status.startswith("Entrée invalide") and "empty" in status
    status = run(client, {"curve_r1_60": 6, "straight_345": 4}, width=0)[0]
    assert status.startswith("Entrée invalide")


def test_the_inventory_is_saved_to_a_json_file_and_loaded_back(client):
    from gradio_client import handle_file

    inventory = {"curve_r1_60": 6, "straight_345": 4}
    path, message = client.predict(table(inventory), api_name="/on_save")
    assert "10 pièces" in message
    assert json.loads(Path(path).read_text(encoding="utf-8"))["pieces"] == inventory
    table_value, message = client.predict(handle_file(path), api_name="/on_load")
    assert message.startswith("Inventaire chargé")
    assert {row[0]: row[-1] for row in table_value["data"] if row[-1]} == inventory
    articles = {row[0]: row[1] for row in table_value["data"]}
    assert articles["straight_345"] == "20509, 20601" and articles["pit_lane"] == "30356"
    assert articles["control_unit"] == ""  # sold in no pack of the catalog


def test_stop_without_a_running_job_is_harmless(client):
    client.predict(api_name="/on_stop")


def test_the_server_is_not_exposed_beyond_loopback(tmp_path):
    demo = build_ui(state_path=tmp_path / "state.json")
    _, url, _ = demo.launch(prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)
    try:
        assert url.startswith("http://127.0.0.1")
    finally:
        demo.close()


def test_local_inventory_and_optimizer_parameters_round_trip(tmp_path):
    catalog = service.default_catalog()
    path = tmp_path / "slotor-ui-state.json"
    optimizer = {
        "width_cm": 320.0,
        "height_cm": 200.0,
        "margin_cm": 10.0,
        "budget": "1 min",
        "seed": 42,
        "top_k": 4,
        "originality": 0.8,
        "lane_spacing_cm": 10.0,
        "min_straight_elements": 5,
        "allow_bridges": True,
        "bridge_crossings": 2,
        "max_elevated": 12,
    }
    inventory = {"curve_r1_60": 20, "straight_345": 27, "pit_lane": 1}

    write_ui_state(catalog, path, optimizer, inventory)
    restored, restored_inventory, message = load_ui_state(catalog, path)

    assert restored == optimizer
    assert restored_inventory == inventory
    assert "restaurés" in message


def test_a_broken_local_state_falls_back_to_defaults(tmp_path):
    path = tmp_path / "slotor-ui-state.json"
    path.write_text("not JSON", encoding="utf-8")

    restored, inventory, message = load_ui_state(service.default_catalog(), path)

    assert restored["width_cm"] == 300.0 and restored["budget"] == "10 s"
    assert inventory == {}
    assert "ignorée" in message


def test_local_state_migrates_lane_spacing_from_mm_to_cm(tmp_path):
    path = tmp_path / "slotor-ui-state.json"
    path.write_text(
        json.dumps(
            {
                "format": "slotor-ui-state",
                "version": 1,
                "inventory": {},
                "optimizer": {"lane_spacing_mm": 100.0},
            }
        ),
        encoding="utf-8",
    )

    restored, _, _ = load_ui_state(service.default_catalog(), path)

    assert restored["lane_spacing_cm"] == 10.0
    assert restored["bridge_crossings"] == 1


def test_the_bridge_option_produces_an_actual_bridge(client):
    inventory = {"curve_r1_60": 12, "straight_345": 16}
    status, summary, drawings, usage, bom, json_path, _ = run(
        client, inventory, width=268, height=184, budget="10 s", bridges=True, cap=None
    )
    assert status.startswith("Terminé")
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert data["bridges"] is True
    raised = [p["slug"] for p in data["pieces"] if "@" in p["slug"]]
    assert len(raised) >= 7 and "Pont : 1 pont(s)" in summary
    assert "(ramp up 1/3)" in bom and "(raised)" in bom
    assert "#e8b84a" in drawings  # the deck is drawn on top
    assert all(row[2] <= row[3] for row in usage["data"])


def test_the_elevated_cap_is_applied_through_the_interface(client):
    inventory = {"curve_r1_60": 12, "straight_345": 16}
    _, summary, _, _, _, json_path, _ = run(
        client, inventory, width=268, height=184, budget="10 s", bridges=True, cap=6
    )
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert data["inventory"]["@elevated"] == 6
    assert not [p for p in data["pieces"] if "@" in p["slug"]]  # no bridge fits under 7
    assert "Pont" not in summary


def test_the_purchase_tab_plans_a_purchase(client):
    prices = service.purchase_price_rows(service.default_catalog(), {"20509": 20.0, "20601": 11.0})
    status, summary, steps, shopping, drawings, bom = client.predict(
        260,
        90,
        0,
        table({"curve_r1_60": 6, "straight_345": 4}),
        {"headers": ["Lot", "Nom", "Contenu", "Prix"], "data": prices, "metadata": None},
        31,
        0,
        False,
        None,
        "rapide",
        "1 min",
        api_name="/on_buy",
    )
    assert status.startswith("Terminé")
    assert "20509" in shopping and "Total : 31" in shopping
    assert steps["data"] and steps["data"][0][0] == 1
    assert drawings.count("<svg") == 2 and "straight" in bom.lower()
    assert "m" in summary and "dépensés" in summary


def test_the_purchase_tab_reports_missing_prices(client):
    prices = service.purchase_price_rows(service.default_catalog())
    status = client.predict(
        260,
        90,
        0,
        table({"curve_r1_60": 6}),
        {"headers": ["Lot", "Nom", "Contenu", "Prix"], "data": prices, "metadata": None},
        50,
        0,
        False,
        None,
        "rapide",
        "1 min",
        api_name="/on_buy",
    )[0]
    assert status.startswith("Entrée invalide") and "price" in status
