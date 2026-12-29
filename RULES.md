# RULES.md — Frozen ruleset for the Carcassonne AI Arena (M0)

This document freezes the exact rules the arena measures against. It is intentionally
specific enough that a second implementation could reproduce our engine's behaviour
tile-for-tile and point-for-point. Where the underlying engine (`wingedsheep/carcassonne`)
diverges from the physical base game or from Board Game Arena (BGA), the divergence is
called out explicitly so that M2 replay conformance and M4 reference values are
interpreted correctly.

The arena is built as a thin, well-tested layer on top of the existing `wingedsheep`
engine rather than a from-scratch reimplementation. This document therefore describes
**the rules as the engine implements them**, which is the contract every later milestone
inherits.

---

## 1. Expansion set

- **Base game only.** `TileSet.BASE`.
- **No river.** The river is explicitly excluded (it only changes the opening and adds
  no scoring rules; excluding it removes a source of opening variance).
- **No Inns & Cathedrals.** No big meeples, no inns, no cathedrals.
- **Abbots: disabled.** `SupplementaryRule.ABBOTS` is **not** enabled, so there is no
  abbot meeple and no "abbot on a monastery" variant.
- **Farmers: enabled.** `SupplementaryRule.FARMERS` is enabled. Farms are scored.

The canonical arena configuration is therefore:

```python
tile_sets = [TileSet.BASE]
supplementary_rules = [SupplementaryRule.FARMERS]
players = 2
```

Meeple types that can appear under this configuration: `NORMAL` (placed on city / road /
monastery) and `FARMER` (placed on a field). `BIG`, `BIG_FARMER`, and `ABBOT` cannot
occur because their enabling tile set / rule is off.

---

## 2. Players

- **2 players only** for the canonical arena. The engine supports N players and the arena
  code is player-count agnostic, but every rating, reference value, and ablation number in
  this project is produced at **2 players**. The mirrored-seed tournament design (M3)
  assumes exactly two seats.
- Each player starts with **7 meeples** and **0 points**.
- Player 0 moves first.

---

## 3. Deck composition

The base deck is **72 tiles** (32 distinct tile types). Full distribution (from
`wingedsheep/carcassonne/tile_sets/base_deck.py`):

| Tile type | Count | | Tile type | Count |
|---|---|---|---|---|
| chapel_with_road | 2 | | city_diagonal_top_right_shield | 1 |
| chapel | 4 | | city_diagonal_top_right_shield_flowers | 1 |
| full_city_with_shield | 1 | | city_diagonal_top_right | 2 |
| city_top_straight_road | 4 | | city_diagonal_top_right_flowers | 1 |
| city_top | 4 | | city_diagonal_top_left_shield_road | 2 |
| city_top_flowers | 1 | | city_diagonal_top_left_road | 3 |
| city_narrow_shield | 2 | | city_bottom_grass_shield | 1 |
| city_narrow | 1 | | city_bottom_grass | 2 |
| city_left_right | 2 | | city_bottom_grass_flowers | 1 |
| city_top_bottom_flowers | 1 | | city_bottom_road_shield | 2 |
| city_top_right | 1 | | city_bottom_road | 1 |
| city_top_left_flowers | 1 | | straight_road | 7 |
| city_top_road_bend_right | 3 | | straight_road_flowers | 1 |
| city_top_road_bend_left | 3 | | bent_road | 8 |
| city_top_crossroads | 3 | | bent_road_flowers | 1 |
| city_diagonal_top_left_road (dup key note below) | — | | three_split_road | 4 |
| | | | crossroads | 1 |

Total = **72**. (`chapel` = monastery with grass; `chapel_with_road` = monastery with a
single road; `flowers` tiles only have garden art on them, see §6.4.)

### 3.1 Starting tile

- One `city_top_straight_road` tile (BGA type 15) starts face up at `(73, 73)`, the centre
  of the grid, belongs to nobody and scores nothing by itself. The other **71** tiles are
  shuffled and drawn. This matches Board Game Arena.
- Before December 2026 the arena shuffled all 72 tiles and had no start tile.

### 3.2 Draw order and determinism

- The deck is a shuffled list; `next_tile` is the head. Determinism is achieved by seeding
  Python's `random` **before** constructing the game state (the arena's `Env` does this).
- A tile that cannot be legally placed anywhere is **discarded** and the
  same player draws the next one. The engine shows this as a `PassAction` in the TILES
  phase. There is no re-shuffle.

---

## 4. Board and coordinates

- Board is a `147 x 147` grid (large enough that no game can reach an edge) of cells addressed as `(row, column)`.
- The starting tile is placed at `Coordinate(row=73, column=73)`.
- A tile may be placed on any empty cell orthogonally adjacent to at least one placed
  tile, in any of its 4 rotations, provided **every** shared edge matches (grass↔grass,
  road↔road, city↔city). See §5.

---

## 5. Legal placement (edge matching)

A rotated tile fits at an empty cell iff:

1. At least one of the four orthogonal neighbours is a placed tile (no floating tiles).
2. For each neighbour that exists, the touching edges have matching terrain:
   - a `GRASS` edge must meet a `GRASS` edge,
   - a `ROAD` edge must meet a `ROAD` edge,
   - a `CITY` edge must meet a `CITY` edge.

Shields, monasteries, and flowers do not affect placement legality; only edge terrain
does. (The river-rotation constraint in the engine is inert here because the river is
excluded.)

---

## 6. Meeple placement and scoring

### 6.1 Turn structure (two-phase)

Each turn is two engine steps:

1. **TILES phase** — the current player places the drawn tile (a `TileAction`), or passes
   (`PassAction`) if it cannot be placed.
2. **MEEPLES phase** — the current player may place **one** meeple on a feature of the
   just-placed tile (`MeepleAction`), or decline (`PassAction`).

After the meeple sub-step, feature closures on/around the placed tile are scored, meeples
on newly-completed features are returned, the next tile is drawn, and the turn passes to
the next player. A meeple may only be placed on the tile **just placed**, and only on a
feature that currently has **no** meeple anywhere along it (you cannot add to a feature an
opponent — or you — already occupy).

### 6.2 Roads

- A road is complete when both ends terminate (at a city, monastery, crossroad, or a
  loop).
- **Score = number of tiles the road spans**, 1 point per tile, awarded when the road
  closes. Majority of meeples on the road takes all the points; ties split full points to
  each tied player (see §6.6).

### 6.3 Cities

- A city is complete when every city edge is enclosed.
- **Score when completed = 2 points per tile + 2 points per shield/pennant** in the city.
- **Incomplete city at game end = 1 point per tile + 1 point per shield** (see §7).

### 6.4 Monasteries

- Tiles with `chapel=True` (`chapel`, `chapel_with_road`) carry a monastery at the centre.
- `*_flowers` tiles show a garden. Gardens matter only with the Abbot, which is disabled, so
  here they are ordinary tiles and take no meeple.
- **Score when completed = 9 points** (the monastery tile plus all 8 surrounding tiles
  present).
- **Incomplete at game end = 1 point per tile present** (the centre tile + however many of
  the 8 neighbours are placed).

### 6.5 Farms (fields) — **the high-risk rule**

- A farmer is placed on a field segment of the just-placed tile and **never returns**; it
  scores only at game end.
- **Scoring rule: 3 points per completed city that the field touches.** (This is the BGA
  default and the value this engine uses. It is *not* the older "4 points per city"
  rule.) A city counts for a field only if the city is **completed** at game end.
- Field connectivity follows the tile field-segment graph (the engine's
  `FarmerConnection` adjacency). Majority of farmers on a connected field takes that
  field's points; ties split (see §6.6). Only completed cities adjacent to the field
  contribute; an incomplete city contributes 0 to any field.

Farms are the single most common source of divergence between hobby implementations. They
have dedicated property tests (M1) and are a primary target of M2 replay conformance.

### 6.6 Majority and ties

- On any scored feature (road / city / field), the player with the **most** meeples on
  that feature receives **all** of its points.
- On a **tie** in meeple count, **each tied player receives the full point value** (points
  are not divided).
- Meeples on a completed road/city/monastery are returned to their owners; farmers are
  never returned.

---

## 7. Endgame scoring (incomplete features)

The game ends when the deck is exhausted (`next_tile is None`). Final scoring adds, for
features still open:

- **Incomplete roads:** 1 point per tile.
- **Incomplete cities:** 1 point per tile + 1 point per shield.
- **Incomplete monasteries:** 1 point per present tile (centre + placed neighbours).
- **Farms:** 3 points per **completed** city the field touches (see §6.5). Incomplete
  cities never contribute to farm scoring.

The winner is the player with the higher total. A tie in total score is a **draw**
(reported by the arena as result `0.5 / 0.5`).

---

## 8. Divergences from BGA / physical base game (running list)

| # | Rule | Physical / BGA | This engine | Handling |
|---|---|---|---|---|
| D1 | Start tile | Fixed face-up start tile; 71 draws | Same since December 2026 | Match |
| D2 | Flowers tiles | Garden, used only by the Abbot | Garden, unused (no Abbot) | Match |
| D3 | Farmer scoring | 3 pts / completed city (BGA default) | 3 pts / completed city | Match — no action |
| D4 | Tie on a feature | Each tied player gets full points | Each tied player gets full points | Match — no action |
| D5 | Unplaceable tile | Discarded, same player draws again | Same since December 2026 | Match |

The edges, cities, roads, monasteries, pennants and counts of all 24 tile types were compared
with BGA's own tile table (`tests/arena/test_bga_tiles.py`).

### 8.1 Scoring bugs fixed in December 2026

An independent scorer (`tests/arena/bga_oracle.py`) disagreed with the engine on more than
half of the first games it checked. Results produced before these fixes are not comparable.

| Bug | Effect |
|---|---|
| A tied feature paid nobody | Tied players lost all points for it |
| A field counted a city once per touching edge | Farmers overpaid |
| The monastery scan moved its own centre | Wrong monastery scores |
| The start tile type had a wrong field definition | Fields joined wrongly |
| One field edge was matched to the wrong neighbour | One field split into two |
| The board ended 17 tiles from the start tile | Lopsided games crashed or wrapped around |
| An unplaceable tile cost the player the turn | Lost turn and lost tile |

---

## 9. What the arena treats as the canonical game

```python
from wingedsheep.carcassonne.tile_sets.tile_sets import TileSet
from wingedsheep.carcassonne.tile_sets.supplementary_rules import SupplementaryRule

CANONICAL_TILE_SETS = [TileSet.BASE]
CANONICAL_SUPPLEMENTARY_RULES = [SupplementaryRule.FARMERS]
CANONICAL_PLAYERS = 2
```

These constants are re-exported from `arena/core/engine.py`. Any experiment that deviates
from them (e.g. an ablation that turns off farmers) must say so explicitly in its run
config, because reference values and ratings are only comparable within one ruleset.
