"""Every base-game tile must match Board Game Arena's own tile table."""
import json
import os
from collections import Counter

from arena.core import engine
from wingedsheep.carcassonne.tile_sets.base_deck import base_tile_counts, base_tiles

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "bga_base_tiles.json")
EDGE = {1: "top", 2: "right", 3: "bottom", 4: "left"}
HALF = {10: "tlt", 11: "trt", 12: "trr", 13: "brr", 14: "brb", 15: "blb", 16: "bll", 17: "tll"}


def _bga(t):
    cities = {k: frozenset(EDGE[i] for i in v) for k, v in t["cities"].items()}
    return (
        frozenset(cities.values()), t["pennant"], t["monastery"],
        frozenset(frozenset(EDGE[i] for i in r) for r in t["roads"]),
        frozenset((frozenset(HALF[i] for i in f["half_edges"]),
                   frozenset(cities[c] for c in f["cities"])) for f in t["fields"]),
    )


def _engine(t):
    cities = [frozenset(s.value for s in g) for g in t.city]
    return (
        frozenset(cities), bool(t.shield), bool(t.chapel),
        frozenset(frozenset(s.value for s in (k.a, k.b) if s.value != "center") for k in t.road),
        frozenset((frozenset(h.value for h in f.tile_connections),
                   frozenset(next(c for c in cities if s.value in c) for s in f.city_sides))
                  for f in t.farms),
    )


def _bga_type(tile, table):
    rotations = [_engine(tile.turn(i)) for i in range(4)]
    hits = [k for k, v in table.items() if _bga(v) in rotations]
    assert len(hits) == 1, f"{tile.description} matches BGA types {hits}"
    return hits[0]


def test_deck_is_identical_to_bga():
    data = json.load(open(DATA))
    ours = Counter()
    for name, count in base_tile_counts.items():
        ours[_bga_type(base_tiles[name], data["tiles"])] += count
    assert ours == {k: v["count"] for k, v in data["tiles"].items()}
    assert sum(ours.values()) == 72


def test_start_tile_is_bgas_and_is_not_drawn_again():
    data = json.load(open(DATA))
    state = engine.new_game(seed=0)
    start = state.get_tile(*engine.START_POSITION)
    assert _bga_type(start, data["tiles"]) == str(data["start_tile_type"])
    drawn = [state.next_tile] + state.deck
    assert len(drawn) == engine.DRAWN_TILES
    assert sum(t.description == engine.START_TILE for t in drawn) == 3
