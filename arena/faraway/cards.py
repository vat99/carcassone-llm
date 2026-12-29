"""Faraway card data: 68 regions and 45 sanctuaries.

``cards.json`` holds the printed facts only (number, colour, icons, quest). See
``RULES_FARAWAY.md`` for how they were checked.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

COLORS = ("red", "green", "blue", "yellow")
WONDERS = ("stone", "chimera", "thistle")
#: Positions in a card's icon vector.
ICONS = COLORS + ("night", "clue") + WONDERS
_INDEX = {name: i for i, name in enumerate(ICONS)}
_CLUE, _W0 = _INDEX["clue"], _INDEX["stone"]


@dataclass(frozen=True)
class Card:
    id: int
    color: str                      # one of COLORS, or "none"
    icons: Tuple[int, ...]          # counts, indexed like ICONS
    requires: Tuple[int, int, int]  # stones, chimeras, thistles needed to score
    kind: Optional[str]             # None, "flat", "per", "color_set"
    fame: int
    targets: Tuple[int, ...]        # ICONS positions, for "per" quests

    @property
    def clues(self) -> int:
        return self.icons[_CLUE]

    def score(self, seen) -> int:
        """Fame for this card, given total icon counts of everything visible."""
        a, b, c = self.requires
        if seen[_W0] < a or seen[_W0 + 1] < b or seen[_W0 + 2] < c:
            return 0
        if self.kind is None:
            return 0
        if self.kind == "flat":
            return self.fame
        if self.kind == "per":
            return self.fame * sum(seen[t] for t in self.targets)
        return self.fame * min(seen[0], seen[1], seen[2], seen[3])  # color_set

    def describe(self) -> str:
        parts = [self.color if self.color != "none" else "colourless"]
        if self.icons[_INDEX["night"]]:
            parts.append("night")
        for name in ("clue",) + WONDERS:
            n = self.icons[_INDEX[name]]
            if n:
                parts.append(f"{n} {name}")
        text = ", ".join(parts)
        if self.kind is None:
            return text + "; no quest"
        if self.kind == "flat":
            quest = f"{self.fame} fame"
        elif self.kind == "per":
            quest = f"{self.fame} fame per " + " or ".join(ICONS[t] for t in self.targets)
        else:
            quest = f"{self.fame} fame per set of all four colours"
        need = " + ".join(f"{n} {w}" for n, w in zip(self.requires, WONDERS) if n)
        return f"{text}; quest: {quest}" + (f", needs {need}" if need else "")


def _card(d: dict) -> Card:
    icons = [0] * len(ICONS)
    if d["color"] != "none":
        icons[_INDEX[d["color"]]] = 1
    icons[_INDEX["night"]] = int(d["night"])
    icons[_CLUE] = d["clues"]
    icons[_W0:] = d["wonders"]
    quest, kind, fame, targets = d["quest"], None, 0, ()
    if quest:
        kind = next(k for k in ("flat", "per", "color_set") if k in quest)
        fame = quest["fame"] if kind == "per" else quest[kind]
        targets = tuple(_INDEX[t] for t in quest.get("per", ()))
    return Card(d["id"], d["color"], tuple(icons), tuple(d["requires"]), kind, fame, targets)


def _load():
    with open(os.path.join(os.path.dirname(__file__), "cards.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    return ({d["id"]: _card(d) for d in data["regions"]},
            {d["id"]: _card(d) for d in data["sanctuaries"]})


REGIONS: Dict[int, Card]
SANCTUARIES: Dict[int, Card]
REGIONS, SANCTUARIES = _load()
