"""Faraway as a benchmark game: adapter and prompt."""
from __future__ import annotations

from typing import List, Tuple

from arena.faraway import engine as fw
from arena.faraway.agents import make_agent
from arena.faraway.cards import REGIONS, SANCTUARIES

RULES = """You are playing Faraway (2 players, Board Game Arena). Highest final fame wins; a tie goes to whoever has the lowest region number in their row.

The game has 8 rounds. Each round:
1. Both players secretly choose a region from their hand of 3, reveal together, and add it to the right end of their row.
2. If your new region's number is higher than your previous one, you are dealt 1 sanctuary plus 1 for each clue icon on all your cards, the new region included. You will keep exactly one of them.
3. Starting with the lowest number just played, each player takes one region from the face-up market into their hand (not in round 8), then keeps one of the sanctuaries they were dealt.

Final scoring runs backwards. All your regions are turned face down and revealed from the LAST one played to the FIRST. When a region is revealed it scores its quest once, counting only the icons on regions revealed so far (itself included) plus all your sanctuaries. If it needs wonders (stone, chimera, thistle) and those are not visible yet, it scores 0. After all regions, each sanctuary scores its quest counting everything.
So a region played early scores with almost your whole row visible, and a region played late scores with little visible but supplies its icons to every earlier region.

Card text: colour, then icons (night, clue, stone, chimera, thistle), then the quest. "N fame per X" multiplies N by the number of X visible. A coloured sanctuary counts as a card of that colour. "Set of all four colours" counts complete red+green+blue+yellow sets."""


def _region(r: int) -> str:
    return f"region {r}: {REGIONS[r].describe()}"


def _sanctuary(x: int) -> str:
    return f"sanctuary: {SANCTUARIES[x].describe()}"


class FarawayGame:
    name = "faraway"
    system = RULES
    anchor = "heuristic"
    default_opponents = ("heuristic", "mc50")

    def new(self, seed: int):
        return fw.new_game(seed)

    def terminal(self, s) -> bool:
        return fw.is_terminal(s)

    def to_act(self, s) -> int:
        return s.to_act

    def legal(self, s) -> list:
        return fw.legal_actions(s)

    def apply(self, s, action):
        return fw.apply(s, action)

    def scores(self, s) -> List[int]:
        return fw.scores(s)

    def result(self, s) -> List[float]:
        return fw.result(s)

    def action_id(self, action) -> str:
        return str(action)

    def observe(self, s, player: int) -> fw.View:
        return fw.view(s, player)

    def make_agent(self, name: str, seed: int = 0):
        return make_agent(name, seed)

    def prompt(self, v: fw.View, legal) -> Tuple[str, list]:
        lines = [f"Round {v.round} of {fw.ROUNDS}."]
        for p in [v.me] + [q for q in range(v.players) if q != v.me]:
            whose = "Your" if p == v.me else "Opponent's"
            lines += ["", f"{whose} row, in the order played:"]
            lines += [f"  {i}. {_region(r)}" for i, r in enumerate(v.tableaus[p], 1)] or ["  (empty)"]
            if v.sanctuaries[p]:
                lines.append(f"{whose} sanctuaries:")
                lines += [f"  - {_sanctuary(x)}" for x in v.sanctuaries[p]]
            if p != v.me and v.known[p]:
                lines.append("Regions you saw the opponent take and that are still in their hand:")
                lines += [f"  - {_region(r)}" for r in v.known[p]]
        if v.phase != fw.PLAY:
            lines += ["", "Your hand:"] + [f"  - {_region(r)}" for r in v.hand]
        if v.phase == fw.PLAY and v.market:
            lines += ["", "Market this round (you will take one after both regions are revealed):"]
            lines += [f"  - {_region(r)}" for r in v.market]
        if v.phase == fw.PICK and v.offer:
            lines += ["", "Sanctuaries you were dealt (you keep one after taking a region):"]
            lines += [f"  - {_sanctuary(x)}" for x in v.offer]
        lines.append("")
        lines.append({fw.PLAY: "Which region do you play?",
                      fw.PICK: "Which region do you take from the market?",
                      fw.SANCTUARY: "Which sanctuary do you keep?"}[v.phase])
        text = _sanctuary if v.phase == fw.SANCTUARY else _region
        lines += [f"{i}: {text(a)}" for i, a in enumerate(legal)]
        return "\n".join(lines), list(legal)
