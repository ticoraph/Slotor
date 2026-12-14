# Slotor

Given an inventory of rails and a rectangular surface, find the **longest closed loop** that can physically be built
with Carrera Digital 132 slot-car track: flat first, then with bridges.

> Independent project, **not affiliated with Carrera**. The brand name is used for descriptive purposes only.

## How it works

1. **Closed seeds**: small valid loops (ovals, stadiums, figure-S shapes for bridges) that fit the surface.
2. **Beam Search**: grows a loop piece by piece, pruning with admissible bounds.
3. **Large Neighborhood Search (LNS)**: removes a contiguous window of a loop and repairs it with a mini-beam, keeping
   only strict improvements.
4. **One validator** checks every loop (closure, inventory, surface, collisions with a penetration tolerance, bridge
   rules). Optimizers, the UI, the benchmark and the tests all call it; no loop scores unless it passes.

A Reinforcement Learning study (MaskablePPO on a masked construction environment) is compared with these baselines
under an equal-budget protocol.

## Status

| Area                                                                                                     | State                                                                                                                                          |
| -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Catalog (SQLite schema, JSON seed, immutable loader, Track Architect inventory import)                   | done                                                                                                                                           |
| Geometry engine and validator (full and incremental)                                                     | done                                                                                                                                           |
| Seeds, Beam Search, LNS                                                                                  | done                                                                                                                                           |
| Special pieces (lane changes, lane-changing curves, pit lane, narrow sections, start line, Control Unit) | placeable, modelled by their Track Architect footprint; driving direction is not modelled                                                      |
| Local Gradio UI (optimize, then "what to buy?")                                                          | done                                                                                                                                           |
| Bridges (3 elements up, 1–3 deck crossings, 3 down)                                                      | validator done; a standard figure-eight seed is tried first, then broader figure-S variants; **no bridged loop has been built physically yet** |
| "Which packs to buy?" (greedy planner around the optimizers, prices entered by the user)                 | done, no optimality guarantee                                                                                                                  |
| RL study and benchmark                                                                                   | done, negative result (below)                                                                                                                  |

Not done yet: physically assembling an optimized circuit to check the working dimensions.

### RL result

At equal wall-clock budget (10 s per run, 10 seeds, 8 fixed test instances, every returned loop re-validated), the
learned policy does **not** beat the LNS: normalized score 0.79 for `rl` against 0.95 for `lns` and `pipeline`
(seeds, beam, then LNS); using the policy as a Beam Search prior is no better than plain beam. Full tables, protocol and
limits are in [benchmarks/REPORT.md](benchmarks/REPORT.md).

## Quick start

```bash
uv sync                                  # environment (Python >= 3.11)
uv run python -m slotor.ui               # local web interface (127.0.0.1 only)
```

The interface has three tabs:

* **Optimize**: set the surface and margin (in cm), choose a time budget and optional bridges; the best loops are drawn
  and exported (JSON, SVG) with the pieces used. The originality slider favors straights at `0`, keeps the original
  longest-loop objective at `0.5`, and favors curved centerline length at `1`.

* **Inventory**: enter how many of each piece you own. A product photo is shown next to a piece when a local,
  unversioned `medias/carrera_products/<pack ref>.jpg` exists.

* **What to buy?**: enter a price for each official pack you would consider and a budget; the planner proposes purchases
  that lengthen the loop the most, with the shopping list and the loop before and after.

The Optimize inputs and inventory are saved automatically to the local, unversioned
`outputs/slotor-ui-state.json` file and restored the next time the interface starts. The Inventory
tab's JSON buttons remain available for named backups and transfers.

## Development

```bash
uv run pytest                            # tests (pytest + hypothesis), a few minutes
uv run ruff check . && uv run ruff format --check .
uv sync --all-extras                     # + RL stack (torch, sb3-contrib, mlflow)
```

Reproduce the benchmark (needs `--all-extras`; trains for several minutes on CPU):

```bash
uv run python -m benchmarks.train_rl     # writes outputs/rl/policy.zip
uv run python -m benchmarks.run --policy outputs/rl/policy.zip --budget 10 --seeds 10
uv run python -m benchmarks.report       # writes benchmarks/REPORT.md
```

Results go to `outputs/` and a local `mlflow.db`, both ignored by Git.

### Softyroyal seed library

Downloaded Softyroyal track JSON can be converted into ordered Slotor sequences with:

```bash
uv run python -m slotor.softyroyal_seeds
```

The command reads `outputs/softyroyal/tracks/`, ignores known border accessories, rejects layouts
containing unsupported track pieces, reconstructs the single closed cycle, de-duplicates it under
rotation and travel direction, and runs Slotor's full validator. It writes the accepted layouts to
`outputs/softyroyal/seeds.jsonl`. When that file exists, the optimization service automatically
uses compatible layouts as Beam Search incumbents and LNS starting loops; every seed is validated
again against the requested inventory and surface. Their validated piece transitions also form a
smoothed statistical prior that re-ranks Beam/LNS candidates when the inventory contains at least
three usable piece types. It never bypasses validation or prunes a candidate by itself.

## Layout

```text
src/slotor/
  catalog/       immutable catalog, JSON seed, inventory import, bridge variants
  db/            SQLite migrations
  geometry/      poses (x, y, theta, level), pieces, connectors, rendering
  validation/    the single validator (full and incremental)
  optimizers/    seeds, bridging, Beam Search, LNS
  envs/ rl/      Gymnasium construction environment, MaskablePPO training (optional extra)
  service.py     background jobs and presentation used by the UI
  purchase.py    "which packs to buy?" planner
  ui/            Gradio interface (no business logic)
benchmarks/      fixed instances, runner, statistics, generated report
tests/           unit, property-based and golden-circuit tests (JSON fixtures)
```

## Data and limits

* Every catalog dimension comes from a documented source with provenance, never from memory; an unknown value is `null`
  and refused. The working dimensions come from Track Architect's geometry, **not from measurements of real track**
  (`verified` means "adopted"). They are flagged in the seed
  (`src/slotor/catalog/seed/carrera_d132.seed.json`) and checked against golden circuits.

* Prices are always entered by the user; the catalog has none.

* Special pieces are placed for their geometry only: nothing checks that lane changes and the pit lane face a consistent
  driving direction, and no piece is mandatory (the Control Unit may be left out). The single-lane straight, the chicane, the
  hairpin and banked curves are not modelled.

* Bridge parts are the standard straights and curves raised one level at a time; that only straights of 34.5 cm and
  curves can be raised is an assumption still to be checked on real parts.

* Track Architect is not scraped and its obfuscated code is not decoded.

## License

[MIT](LICENSE)
