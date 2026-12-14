"""Gradio front end: wires widgets to ``slotor.service``; no business logic lives here (D2)."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

import gradio as gr

from slotor import service
from slotor.catalog import Catalog

BUDGETS = {"10 s": 10.0, "1 min": 60.0, "5 min": 300.0}
POLL_SECONDS = 0.5
_PHOTO_WIDTH_PX = 240
LANE_SPACING_MM = 100.0  # slot-to-slot distance given by the user (not measured here)
_MM_PER_CM = 10.0  # surface and margin are typed in cm; the service works in mm
_USAGE_HEADERS = ["Référence", "Pièce", "Utilisées", "Disponibles", "Restantes"]
_EMPTY_OUTPUT = ("", "", "", [], "", None, None)
EFFORTS = {"rapide": "fast", "normal": "normal", "approfondie": "thorough"}
PURCHASE_BUDGETS = {"1 min": 60.0, "5 min": 300.0, "15 min": 900.0}
UI_STATE_FORMAT = "slotor-ui-state"
UI_STATE_VERSION = 1
DEFAULT_UI_STATE_PATH = Path(__file__).resolve().parents[3] / "outputs" / "slotor-ui-state.json"

_OPTIMIZER_DEFAULTS = {
    "width_cm": 300.0,
    "height_cm": 144.0,
    "margin_cm": 0.0,
    "budget": "10 s",
    "seed": 0,
    "top_k": 3,
    "originality": 0.5,
    "lane_spacing_cm": LANE_SPACING_MM / _MM_PER_CM,
    "min_straight_elements": 0,
    "allow_bridges": False,
    "bridge_crossings": 1,
    "max_elevated": None,
}


def load_ui_state(catalog: Catalog, path: Path) -> tuple[dict[str, object], dict[str, int], str]:
    """Load trusted-local UI state defensively; bad files fall back to defaults."""
    defaults = dict(_OPTIMIZER_DEFAULTS)
    if not path.is_file():
        return defaults, {}, ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != UI_STATE_FORMAT or data.get("version") != UI_STATE_VERSION:
            raise ValueError("format ou version incompatible")
        raw_inventory = data.get("inventory", {})
        if not isinstance(raw_inventory, dict):
            raise ValueError("inventaire invalide")
        inventory = service.inventory_from_rows(
            catalog, [[slug, count] for slug, count in raw_inventory.items()]
        )
        raw = data.get("optimizer", {})
        if not isinstance(raw, dict):
            raise ValueError("paramètres invalides")
        # Version 1 initially stored this display value in millimetres. Keep existing local state.
        if "lane_spacing_cm" not in raw and "lane_spacing_mm" in raw:
            raw["lane_spacing_cm"] = float(raw["lane_spacing_mm"]) / _MM_PER_CM
        state = {**defaults, **{key: raw[key] for key in defaults.keys() & raw.keys()}}
        state["width_cm"] = float(state["width_cm"])
        state["height_cm"] = float(state["height_cm"])
        state["margin_cm"] = float(state["margin_cm"])
        if state["width_cm"] <= 0 or state["height_cm"] <= 0 or state["margin_cm"] < 0:
            raise ValueError("dimensions invalides")
        if state["budget"] not in BUDGETS:
            raise ValueError("budget de calcul invalide")
        state["seed"] = int(state["seed"])
        state["top_k"] = int(state["top_k"])
        if not 1 <= state["top_k"] <= 5:
            raise ValueError("nombre de circuits invalide")
        state["originality"] = float(state["originality"])
        if not 0.0 <= state["originality"] <= 1.0:
            raise ValueError("originalité invalide")
        lane = state["lane_spacing_cm"]
        state["lane_spacing_cm"] = None if lane in (None, "") else float(lane)
        straight = int(state["min_straight_elements"])
        if straight < 0:
            raise ValueError("ligne droite minimale invalide")
        state["min_straight_elements"] = straight
        state["allow_bridges"] = bool(state["allow_bridges"])
        state["bridge_crossings"] = int(state["bridge_crossings"])
        if not 1 <= state["bridge_crossings"] <= 3:
            raise ValueError("nombre de branches franchies invalide")
        cap = state["max_elevated"]
        state["max_elevated"] = None if cap in (None, "") else int(cap)
        if state["max_elevated"] is not None and state["max_elevated"] < 0:
            raise ValueError("limite de pont invalide")
        return state, inventory, f"Paramètres locaux restaurés depuis {path}."
    except (OSError, UnicodeDecodeError, ValueError, TypeError, AttributeError) as exc:
        return defaults, {}, f"Sauvegarde locale ignorée ({exc})."


def write_ui_state(
    catalog: Catalog,
    path: Path,
    optimizer: dict[str, object],
    inventory: dict[str, int],
) -> None:
    """Atomically persist inventory and optimizer inputs on the local machine."""
    data = {
        "format": UI_STATE_FORMAT,
        "version": UI_STATE_VERSION,
        "catalog": catalog.name,
        "inventory": {slug: count for slug, count in sorted(inventory.items()) if count > 0},
        "optimizer": optimizer,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def build_ui(catalog: Catalog | None = None, state_path: Path | None = None) -> gr.Blocks:
    catalog = catalog or service.default_catalog()
    state_path = DEFAULT_UI_STATE_PATH if state_path is None else state_path
    saved, saved_inventory, restore_message = load_ui_state(catalog, state_path)
    jobs: dict[str, service.OptimizationJob] = {}
    export_dir = Path(tempfile.mkdtemp(prefix="slotor-"))

    photos = service.piece_photos(catalog)
    pack_refs = service.piece_pack_refs(catalog)
    if photos:
        gr.set_static_paths(paths=[service.PHOTO_DIR])

    def photo_rows(inventory: dict[str, int] | None = None) -> list[list[object]]:
        """Inventory rows with the pack references and a thumbnail (display only, may be empty)."""
        rows = []
        for slug, name, quantity in service.inventory_rows(catalog, inventory):
            path = photos.get(slug)
            cell = (
                f'<img src="/gradio_api/file={quote(str(path))}" alt="" width="{_PHOTO_WIDTH_PX}">'
                if path
                else ""
            )
            rows.append([slug, ", ".join(pack_refs.get(slug, ())), cell, name, quantity])
        return rows

    def on_save(rows):
        try:
            inventory = service.inventory_from_rows(catalog, rows)
        except ValueError as exc:
            gr.Warning(str(exc))
            return None, f"Enregistrement refusé : {exc}"
        count = sum(inventory.values())
        return (
            service.write_inventory(catalog, inventory, export_dir),
            f"Inventaire prêt à télécharger : {count} pièces.",
        )

    def on_load(path):
        if not path:
            return gr.update(), ""
        try:
            text = Path(path).read_text(encoding="utf-8")
            inventory = service.inventory_from_json(catalog, text)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            gr.Warning(str(exc))
            return gr.update(), f"Chargement refusé : {exc}"
        return photo_rows(inventory), f"Inventaire chargé : {sum(inventory.values())} pièces."

    def optimizer_state(
        width,
        height,
        margin,
        budget_label,
        seed,
        top_k,
        originality,
        lane,
        min_straight,
        bridges,
        bridge_crossings,
        cap,
    ) -> dict[str, object]:
        return {
            "width_cm": float(width),
            "height_cm": float(height),
            "margin_cm": float(margin or 0),
            "budget": str(budget_label),
            "seed": int(seed or 0),
            "top_k": int(top_k),
            "originality": float(originality),
            "lane_spacing_cm": None if lane in (None, "") else float(lane),
            "min_straight_elements": int(min_straight or 0),
            "allow_bridges": bool(bridges),
            "bridge_crossings": int(bridge_crossings),
            "max_elevated": None if cap in (None, "") else int(cap),
        }

    def on_autosave(
        width,
        height,
        margin,
        budget_label,
        seed,
        top_k,
        originality,
        lane,
        min_straight,
        bridges,
        bridge_crossings,
        cap,
        rows,
    ):
        try:
            inventory = service.inventory_from_rows(catalog, rows)
            state = optimizer_state(
                width,
                height,
                margin,
                budget_label,
                seed,
                top_k,
                originality,
                lane,
                min_straight,
                bridges,
                bridge_crossings,
                cap,
            )
            write_ui_state(catalog, state_path, state, inventory)
        except (OSError, ValueError, TypeError) as exc:
            gr.Warning(str(exc))
            return f"Sauvegarde locale impossible : {exc}"
        return "Paramètres et inventaire sauvegardés localement."

    def on_run(
        width,
        height,
        margin,
        budget_label,
        seed,
        top_k,
        originality,
        lane,
        min_straight,
        bridges,
        bridge_crossings,
        cap,
        rows,
        request: gr.Request,
    ):
        key = request.session_hash
        previous = jobs.get(key)
        if previous is not None:
            previous.cancel()
        try:
            req = service.OptimizeRequest(
                surface_width_mm=float(width) * _MM_PER_CM,
                surface_height_mm=float(height) * _MM_PER_CM,
                margin_mm=float(margin or 0) * _MM_PER_CM,
                inventory=service.inventory_from_rows(catalog, rows),
                time_budget_s=BUDGETS[budget_label],
                seed=int(seed or 0),
                top_k=int(top_k),
                originality=float(originality),
                lane_spacing_mm=float(lane) * _MM_PER_CM if lane else None,
                min_straight_elements=int(min_straight or 0),
                allow_bridges=bool(bridges),
                bridge_crossings=int(bridge_crossings),
                max_elevated=int(cap) if bridges and cap not in (None, "") else None,
            )
            problem = service.build_problem(catalog, req)
            write_ui_state(
                catalog,
                state_path,
                optimizer_state(
                    width,
                    height,
                    margin,
                    budget_label,
                    seed,
                    top_k,
                    originality,
                    lane,
                    min_straight,
                    bridges,
                    bridge_crossings,
                    cap,
                ),
                req.inventory,
            )
        except (OSError, ValueError, TypeError) as exc:
            gr.Warning(str(exc))
            yield (f"Entrée invalide : {exc}", *_EMPTY_OUTPUT[1:])
            return
        job = service.OptimizationJob(
            problem,
            seed=req.seed,
            time_budget_s=req.time_budget_s,
            top_k=req.top_k,
            originality=req.originality,
        )
        jobs[key] = job
        job.start()
        while True:
            snapshot = job.snapshot()
            shown = service.present(problem, snapshot, req.lane_spacing_mm)
            finished = snapshot.status != "running"
            json_path, svg_path = (
                service.write_exports(shown, export_dir) if finished else (None, None)
            )
            yield (
                shown.status,
                shown.summary,
                shown.drawings_html,
                shown.usage,
                shown.bom,
                json_path,
                svg_path,
            )
            if finished:
                return
            time.sleep(POLL_SECONDS)

    def on_stop(request: gr.Request):
        job = jobs.get(request.session_hash)
        if job is not None:
            job.cancel()

    purchase_jobs: dict[str, object] = {}

    def on_buy(
        width,
        height,
        margin,
        inventory_rows,
        price_rows,
        budget,
        support,
        bridges,
        cap,
        effort_label,
        time_label,
        request: gr.Request,
    ):
        key = request.session_hash
        previous = purchase_jobs.get(key)
        if previous is not None:
            previous.cancel()
        try:
            req = service.PurchaseRequest(
                surface_width_mm=float(width) * _MM_PER_CM,
                surface_height_mm=float(height) * _MM_PER_CM,
                margin_mm=float(margin or 0) * _MM_PER_CM,
                inventory=service.inventory_from_rows(catalog, inventory_rows),
                prices=service.prices_from_rows(price_rows),
                budget=float(budget or 0),
                support_price=float(support or 0),
                allow_bridges=bool(bridges),
                max_elevated=int(cap) if bridges and cap not in (None, "") else None,
                effort=EFFORTS[effort_label],
                time_budget_s=PURCHASE_BUDGETS[time_label],
            )
            problem, options = service.build_purchase(catalog, req)
        except (ValueError, TypeError) as exc:
            gr.Warning(str(exc))
            yield (f"Entrée invalide : {exc}", "", [], "", "", "")
            return
        job = service.create_purchase_job(problem, options, req)
        purchase_jobs[key] = job
        job.start()
        while True:
            snapshot = job.snapshot()
            shown = service.present_purchase(problem, snapshot, req)
            yield (
                shown.status, shown.summary, shown.steps, shown.shopping_list,
                shown.drawings_html, shown.bom,
            )  # fmt: skip
            if snapshot.status != "running":
                return
            time.sleep(POLL_SECONDS)

    def on_buy_stop(request: gr.Request):
        job = purchase_jobs.get(request.session_hash)
        if job is not None:
            job.cancel()

    with gr.Blocks(title="Slotor") as demo:
        gr.Markdown(
            "# Slotor — le plus long circuit fermé\n"
            "Projet indépendant, non affilié à Carrera. Saisissez la surface et votre inventaire : "
            "chaque circuit affiché a été validé (inventaire, surface, fermeture, collisions)."
        )
        with gr.Tabs():
            with gr.Tab("Optimiser"), gr.Row():
                with gr.Column(scale=1):
                    width = gr.Number(saved["width_cm"], label="Largeur de la surface (cm)")
                    height = gr.Number(saved["height_cm"], label="Profondeur de la surface (cm)")
                    margin = gr.Number(saved["margin_cm"], label="Marge (cm)")
                    budget = gr.Dropdown(
                        list(BUDGETS), value=saved["budget"], label="Budget de calcul"
                    )
                    seed = gr.Number(saved["seed"], precision=0, label="Graine (reproductibilité)")
                    top_k = gr.Slider(
                        1,
                        5,
                        value=saved["top_k"],
                        step=1,
                        label="Nombre de circuits proposés",
                    )
                    originality = gr.Slider(
                        0.0,
                        1.0,
                        value=saved["originality"],
                        step=0.05,
                        label="Originalité — 0 : droites · 0,5 : longueur · 1 : courbes",
                    )
                    lane = gr.Number(
                        saved["lane_spacing_cm"],
                        label="Entraxe des fentes (cm), pour la longueur des deux voies",
                    )
                    min_straight = gr.Number(
                        saved["min_straight_elements"],
                        precision=0,
                        minimum=0,
                        label=(
                            "Ligne droite minimale (éléments de 34,5 cm ; "
                            "voie des stands autorisée)"
                        ),
                    )
                    bridges = gr.Checkbox(
                        saved["allow_bridges"],
                        label=(
                            "Autoriser les ponts (expérimental : 3 éléments pour monter, "
                            "au moins 1 de tablier, 3 pour descendre ; supports à acheter à part)"
                        ),
                    )
                    bridge_crossings = gr.Dropdown(
                        [1, 2, 3],
                        value=saved["bridge_crossings"],
                        label="Branches franchies par pont",
                    )
                    cap = gr.Number(
                        saved["max_elevated"],
                        precision=0,
                        label="Pièces surélevées au maximum (vide = illimité ; supports à prévoir)",
                    )
                    gr.Markdown("Les quantités se saisissent dans l'onglet **Inventaire**.")
                    autosave_msg = gr.Markdown(restore_message)
                with gr.Column(scale=2):
                    with gr.Row():
                        run_btn = gr.Button("Optimiser", variant="primary")
                        stop_btn = gr.Button("Arrêter")
                    status = gr.Markdown()
                    summary = gr.Markdown()
                    drawings = gr.HTML()
                    usage = gr.Dataframe(
                        headers=_USAGE_HEADERS, interactive=False, label="Pièces utilisées"
                    )
                    bom = gr.Textbox(label="Nomenclature", lines=8, interactive=False)
                    with gr.Row():
                        json_file = gr.File(label="Export JSON")
                        svg_file = gr.File(label="Export SVG")

            with gr.Tab("Inventaire"):
                inventory = gr.Dataframe(
                    value=photo_rows(saved_inventory),
                    headers=["Code", "Réf. article", "Photo", "Pièce", "Quantité"],
                    datatype=["str", "str", "html", "str", "number"],
                    interactive=True,
                    static_columns=[0, 1, 2, 3],
                    column_widths=["18%", "12%", "28%", "30%", "12%"],
                    wrap=True,
                    label="Inventaire (quantité modifiable)",
                    type="array",
                )
                with gr.Row():
                    save_btn = gr.Button("Enregistrer l'inventaire (JSON)")
                    load_btn = gr.UploadButton(
                        "Charger un inventaire (JSON)", file_types=[".json"], type="filepath"
                    )
                inventory_msg = gr.Markdown()
                inventory_file = gr.File(label="Fichier d'inventaire", interactive=False)

            with gr.Tab("Que racheter ?"):
                gr.Markdown(
                    "Combien de longueur gagne-t-on avec un budget de rails ? Saisissez le "
                    "**prix de chaque lot que vous envisagez d'acheter** (le catalogue n'en "
                    "contient pas ; laissez vide un lot écarté) et un budget dans la même unité. "
                    "Chaque longueur annoncée est celle d'un circuit validé."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        b_width = gr.Number(300, label="Largeur de la surface (cm)")
                        b_height = gr.Number(144, label="Profondeur de la surface (cm)")
                        b_margin = gr.Number(0, label="Marge (cm)")
                        b_budget = gr.Number(100, label="Budget d'achat")
                        b_support = gr.Number(
                            0, label="Prix d'un support de pont (compté par élément surélevé)"
                        )
                        b_bridges = gr.Checkbox(False, label="Autoriser les ponts (expérimental)")
                        b_cap = gr.Number(
                            None,
                            precision=0,
                            label="Supports possédés = éléments surélevés max (vide : à acheter)",
                        )
                        b_effort = gr.Dropdown(
                            list(EFFORTS), value="normal", label="Précision de l'estimation"
                        )
                        b_time = gr.Dropdown(
                            list(PURCHASE_BUDGETS), value="5 min", label="Temps de calcul maximal"
                        )
                        b_inventory = gr.Dataframe(
                            value=service.inventory_rows(catalog),
                            headers=["Référence", "Pièce", "Quantité"],
                            datatype=["str", "str", "number"],
                            interactive=True,
                            static_columns=[0, 1],
                            column_widths=["30%", "45%", "25%"],
                            wrap=True,
                            label="Ce que vous possédez déjà (quantité modifiable)",
                            type="array",
                        )
                        b_prices = gr.Dataframe(
                            value=service.purchase_price_rows(catalog),
                            headers=["Lot", "Nom", "Contenu", "Prix"],
                            datatype=["str", "str", "str", "number"],
                            interactive=True,
                            static_columns=[0, 1, 2],
                            wrap=True,
                            label="Prix des lots (à saisir)",
                            type="array",
                        )
                    with gr.Column(scale=2):
                        with gr.Row():
                            b_run = gr.Button("Planifier les achats", variant="primary")
                            b_stop = gr.Button("Arrêter")
                        b_status = gr.Markdown()
                        b_summary = gr.Markdown()
                        b_steps = gr.Dataframe(
                            headers=service.PURCHASE_HEADERS,
                            interactive=False,
                            label="Achats, dans l'ordre",
                        )
                        b_list = gr.Textbox(label="Liste de courses", lines=6, interactive=False)
                        b_drawings = gr.HTML()
                        b_bom = gr.Textbox(
                            label="Nomenclature du circuit obtenu", lines=8, interactive=False
                        )

        optimizer_inputs = [
            width,
            height,
            margin,
            budget,
            seed,
            top_k,
            originality,
            lane,
            min_straight,
            bridges,
            bridge_crossings,
            cap,
            inventory,
        ]
        for component in optimizer_inputs:
            component.change(
                on_autosave,
                inputs=optimizer_inputs,
                outputs=autosave_msg,
                show_progress="hidden",
            )

        save_btn.click(on_save, inputs=[inventory], outputs=[inventory_file, inventory_msg])
        load_btn.upload(on_load, inputs=[load_btn], outputs=[inventory, inventory_msg])
        run_btn.click(
            on_run,
            inputs=optimizer_inputs,
            outputs=[status, summary, drawings, usage, bom, json_file, svg_file],
        )
        stop_btn.click(on_stop, inputs=None, outputs=None)
        b_run.click(
            on_buy,
            inputs=[
                b_width, b_height, b_margin, b_inventory, b_prices, b_budget, b_support,
                b_bridges, b_cap, b_effort, b_time,
            ],
            outputs=[b_status, b_summary, b_steps, b_list, b_drawings, b_bom],
        )  # fmt: skip
        b_stop.click(on_buy_stop, inputs=None, outputs=None)
    return demo


def main() -> None:
    """Serve on the loopback interface only: this is a local tool, never exposed."""
    build_ui().queue().launch(server_name="127.0.0.1", inbrowser=True, share=False)
