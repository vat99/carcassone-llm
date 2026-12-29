"""Carcassonne as a benchmark game: adapter and prompt."""
from __future__ import annotations

from collections import Counter
from typing import List, Tuple

from arena.agents.greedy import GreedyAgent
from arena.agents.heuristic import HeuristicAgent
from arena.agents.mcts import MCTSAgent
from arena.agents.planner import PlannerAgent
from arena.agents.random_agent import RandomAgent
from arena.core import encoding, engine
from wingedsheep.carcassonne.objects.actions.meeple_action import MeepleAction
from wingedsheep.carcassonne.objects.actions.tile_action import TileAction
from wingedsheep.carcassonne.objects.meeple_type import MeepleType

RULES = """You are playing Carcassonne (base game with farmers, 2 players, Board Game Arena rules). Highest final score wins.

Turn: place the drawn tile next to the existing tiles so that every touching edge matches (city to city, road to road, field to field). Then you may place one of your 7 meeples on a feature of that tile, if no meeple of either player is already anywhere on that connected feature. Then completed features score and their meeples return to their owners.

Scoring:
- City: 2 points per tile and 2 per pennant when completed. At game end an unfinished city gives 1 per tile and 1 per pennant.
- Road: 1 point per tile, completed or not.
- Monastery: 9 points when all 8 surrounding cells are filled. At game end, 1 for itself plus 1 per filled surrounding cell.
- Field: a farmer stays until the game ends, then its field gives 3 points per completed city it touches.
- The player with most meeples on a feature takes all its points. If tied, each tied player gets the full points.
A tile that fits nowhere is discarded and you draw again. The game ends when the deck is empty.

Coordinates are (row, column). Row numbers grow to the south and column numbers grow to the east. Edges are N, E, S, W. Features that share a tile are joined only where the tile text joins them, for example "city N+E" is one city and "city N | city E" is two."""

_EDGE = {"top": "N", "right": "E", "bottom": "S", "left": "W"}
_ORDER = "NESW"
_HALF = {"tlt": "N(west half)", "trt": "N(east half)", "trr": "E(north half)", "brr": "E(south half)",
         "brb": "S(east half)", "blb": "S(west half)", "bll": "W(south half)", "tll": "W(north half)"}
_PAIRS = (("tlt", "trt", "N"), ("trr", "brr", "E"), ("brb", "blb", "S"), ("bll", "tll", "W"))


def _join(sides) -> str:
    return "+".join(sorted((_EDGE[s] for s in sides), key=_ORDER.index))


def _road_sides(connection) -> List[str]:
    return [s.value for s in (connection.a, connection.b) if s.value != "center"]


def _field(farm) -> str:
    halves = {h.value for h in farm.tile_connections}
    parts = []
    for a, b, edge in _PAIRS:
        if a in halves and b in halves:
            parts.append(edge)
        else:
            parts += [_HALF[h] for h in (a, b) if h in halves]
    text = "+".join(parts)
    if farm.city_sides:
        text += " touching city " + _join({s.value for s in farm.city_sides})
    return text


def describe_tile(tile) -> str:
    parts = ["city " + _join(s.value for s in g) for g in tile.city]
    if tile.shield:
        parts[0] += " with pennant"
    parts += ["road " + _join(_road_sides(k)) for k in tile.road]
    if tile.chapel:
        parts.append("monastery")
    used = {s.value for g in tile.city for s in g} | {s for k in tile.road for s in _road_sides(k)}
    rest = _join(e for e in _EDGE if e not in used)
    if rest:
        parts.append("open field " + rest)
    return " | ".join(parts)


def describe_meeple(tile, side: str, farmer: bool) -> str:
    if farmer:
        farm = next(f for f in tile.farms if side in [p.value for p in f.farmer_positions])
        return "farmer on field " + _field(farm)
    if side == "center":
        return "monk on the monastery"
    for group in tile.city:
        if side in [s.value for s in group]:
            return "knight in city " + _join(s.value for s in group)
    road = next(k for k in tile.road if side in _road_sides(k))
    return "thief on road " + _join(_road_sides(road))


class CarcassonneGame:
    name = "carcassonne"
    system = RULES
    anchor = "heuristic"
    default_opponents = ("planner50", "planner")

    def new(self, seed: int):
        return engine.new_game(seed=seed)

    def terminal(self, s) -> bool:
        return engine.is_terminal(s)

    def to_act(self, s) -> int:
        return s.current_player

    def legal(self, s) -> list:
        return engine.legal_actions(s)

    def apply(self, s, action):
        return engine.apply_action(s, action)

    def scores(self, s) -> List[int]:
        return engine.scores(s)

    def result(self, s) -> List[float]:
        return engine.result(s)

    def action_id(self, action) -> str:
        return encoding.action_id(action)

    def observe(self, s, player: int):
        """Built-in agents take the state; the search agent reshuffles the deck."""
        return s

    def make_agent(self, name: str, seed: int = 0):
        simple = {"random": RandomAgent, "greedy": GreedyAgent, "heuristic": HeuristicAgent,
                  "planner": PlannerAgent}
        if name in simple:
            return simple[name](seed=seed, name=name)
        if name == "planner50":
            return PlannerAgent(seed=seed, name=name, share=0.5)
        if name.startswith("mcts") and name[4:].isdigit():
            return MCTSAgent(simulations=int(name[4:]), seed=seed, name=name)
        raise ValueError(f"unknown Carcassonne agent: {name}")

    def prompt(self, s, legal) -> Tuple[str, list]:
        me = s.current_player
        who = lambda p: "you" if p == me else "opponent"
        cells = [(r, c, t) for r, row in enumerate(s.board) for c, t in enumerate(row) if t is not None]
        meeples = {}
        for p, placed in enumerate(s.placed_meeples):
            for m in placed:
                w = m.coordinate_with_side
                r, c = w.coordinate.row, w.coordinate.column
                text = describe_meeple(s.board[r][c], w.side.value, m.meeple_type == MeepleType.FARMER)
                meeples.setdefault((r, c), []).append(f"{who(p)}: {text}")
        lines = [f"Score: you {s.scores[me]}, opponent {s.scores[1 - me]}. "
                 f"Meeples in hand: you {s.meeples[me]}, opponent {s.meeples[1 - me]}.",
                 "", "Tiles on the board:"]
        for r, c, t in cells:
            mark = "".join(f" [{m}]" for m in meeples.get((r, c), ()))
            lines.append(f"({r},{c}) {describe_tile(t)}{mark}")
        left = Counter(describe_tile(t) for t in s.deck)
        lines += ["", f"Tiles still to be drawn after this one ({len(s.deck)}), as printed before rotation:"]
        lines += [f"{n}x {d}" for d, n in sorted(left.items())] or ["none"]

        options, shown = [], set()
        if isinstance(legal[0], TileAction):
            lines += ["", f"You drew: {describe_tile(s.next_tile)}", "", "Where do you place it?"]
            for a in sorted(legal, key=lambda a: (a.coordinate.row, a.coordinate.column, a.tile_rotations)):
                text = f"({a.coordinate.row},{a.coordinate.column}) as {describe_tile(a.tile)}"
                if text not in shown:  # a symmetric tile looks the same after rotation
                    shown.add(text)
                    options.append((a, text))
        else:
            last = s.last_tile_action
            lines += ["", f"You just placed ({last.coordinate.row},{last.coordinate.column}) "
                          f"{describe_tile(last.tile)}", "", "Do you place a meeple on it?"]
            for a in legal:
                if isinstance(a, MeepleAction):
                    options.append((a, describe_meeple(last.tile, a.coordinate_with_side.side.value,
                                                       a.meeple_type == MeepleType.FARMER)))
                else:
                    options.append((a, "no meeple"))
        lines += [f"{i}: {text}" for i, (_, text) in enumerate(options)]
        return "\n".join(lines), [a for a, _ in options]
