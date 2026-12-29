"""Faraway rules engine (2 to 6 players), written from the published rulebook.

Cards are plain ints: region numbers 1-68 and sanctuary ids 1-45. ``State``
holds everything, including hidden cards. Agents never receive it; they get a
``View``, which contains only what that seat could know at a real table.

Simultaneous play is modelled as sealed commitments: seats are asked one after
another, nothing is revealed until every seat has committed, and a ``View``
does not say whether anyone else has committed.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from arena.faraway.cards import ICONS, REGIONS, SANCTUARIES

ROUNDS = 8
HAND = 3
PLAY, PICK, SANCTUARY, OVER = "play", "pick", "sanctuary", "over"


def score_breakdown(tableau: Sequence[int], sanctuaries: Sequence[int]) -> Tuple[List[int], List[int]]:
    """(fame per region in play order, fame per sanctuary) at the end of the game.

    Regions are flipped face down and revealed from the last one played back to
    the first. Each scores against the regions revealed so far plus all sanctuaries.
    """
    seen = [0] * len(ICONS)
    for s in sanctuaries:
        for i, n in enumerate(SANCTUARIES[s].icons):
            seen[i] += n
    regions = []
    for r in reversed(tableau):
        card = REGIONS[r]
        for i, n in enumerate(card.icons):
            if n:
                seen[i] += n
        regions.append(card.score(seen))
    return regions[::-1], [SANCTUARIES[s].score(seen) for s in sanctuaries]


def score(tableau: Sequence[int], sanctuaries: Sequence[int]) -> int:
    regions, extra = score_breakdown(tableau, sanctuaries)
    return sum(regions) + sum(extra)


def clues(tableau: Sequence[int], sanctuaries: Sequence[int]) -> int:
    return sum(REGIONS[r].clues for r in tableau) + sum(SANCTUARIES[s].clues for s in sanctuaries)


class State:
    __slots__ = ("players", "round", "phase", "tableaus", "sanctuaries", "hands", "known",
                 "offers", "market", "region_deck", "sanctuary_deck", "removed",
                 "committed", "queue")

    def copy(self) -> "State":
        s = object.__new__(State)
        s.players, s.round, s.phase = self.players, self.round, self.phase
        for name in ("tableaus", "sanctuaries", "hands", "known", "offers"):
            setattr(s, name, [x[:] for x in getattr(self, name)])
        for name in ("market", "region_deck", "sanctuary_deck", "removed", "queue"):
            setattr(s, name, getattr(self, name)[:])
        s.committed = dict(self.committed)
        return s

    @property
    def to_act(self) -> Optional[int]:
        if self.phase == PLAY:
            return next(p for p in range(self.players) if p not in self.committed)
        return self.queue[0] if self.queue else None


def new_game(seed: int, players: int = 2) -> State:
    if not 2 <= players <= 6:
        raise ValueError("Faraway is for 2 to 6 players")
    rng = random.Random(seed)
    s = object.__new__(State)
    s.players, s.round, s.phase = players, 1, PLAY
    s.region_deck = sorted(REGIONS)
    s.sanctuary_deck = sorted(SANCTUARIES)
    rng.shuffle(s.region_deck)
    rng.shuffle(s.sanctuary_deck)
    s.hands = [[s.region_deck.pop() for _ in range(HAND)] for _ in range(players)]
    s.market = [s.region_deck.pop() for _ in range(players + 1)]
    s.tableaus = [[] for _ in range(players)]
    s.sanctuaries = [[] for _ in range(players)]
    s.offers = [[] for _ in range(players)]
    #: Cards in each hand that everyone saw being taken from the market.
    s.known = [[] for _ in range(players)]
    s.removed = []
    s.committed, s.queue = {}, []
    return s


def legal_actions(s: State) -> List[int]:
    if s.phase == PLAY:
        return sorted(s.hands[s.to_act])
    if s.phase == PICK:
        return sorted(s.market)
    if s.phase == SANCTUARY:
        return sorted(s.offers[s.to_act])
    return []


def is_terminal(s: State) -> bool:
    return s.phase == OVER


def advance(s: State, action: int, player: Optional[int] = None) -> State:
    """Apply ``action`` in place and return ``s``. ``apply`` is the copying form."""
    p = s.to_act if player is None else player
    if s.phase == PLAY:
        if action not in s.hands[p] or p in s.committed:
            raise ValueError(f"seat {p} cannot play region {action}")
        s.committed[p] = action
        if len(s.committed) == s.players:
            _reveal(s)
    elif s.phase == PICK:
        s.market.remove(action)
        s.hands[p].append(action)
        s.known[p].append(action)
        if s.offers[p]:
            s.phase = SANCTUARY
        else:
            _next_in_queue(s)
    elif s.phase == SANCTUARY:
        s.offers[p].remove(action)
        s.sanctuaries[p].append(action)
        s.sanctuary_deck[:0] = s.offers[p]  # the deck is drawn from the end
        s.offers[p] = []
        _next_in_queue(s)
    else:
        raise ValueError("the game is over")
    return s


def apply(s: State, action: int) -> State:
    return advance(s.copy(), action)


def _reveal(s: State) -> None:
    order = sorted(range(s.players), key=lambda p: s.committed[p])
    for p in order:
        card = s.committed[p]
        s.hands[p].remove(card)
        if card in s.known[p]:
            s.known[p].remove(card)
        found = bool(s.tableaus[p]) and card > s.tableaus[p][-1]
        s.tableaus[p].append(card)
        if found:
            n = 1 + clues(s.tableaus[p], s.sanctuaries[p])
            s.offers[p] = [s.sanctuary_deck.pop() for _ in range(min(n, len(s.sanctuary_deck)))]
    s.committed = {}
    s.queue = order
    _begin_turn(s)


def _begin_turn(s: State) -> None:
    """Start the exploration turn of the seat at the head of the queue."""
    while s.queue:
        if s.round < ROUNDS:
            s.phase = PICK
            return
        if s.offers[s.queue[0]]:
            s.phase = SANCTUARY
            return
        s.queue.pop(0)
    s.removed += s.market
    s.market = []
    if s.round == ROUNDS:
        s.phase = OVER
        return
    s.round += 1
    s.phase = PLAY
    # No market is needed in the last round: nobody takes a region then.
    if s.round < ROUNDS:
        s.market = [s.region_deck.pop() for _ in range(s.players + 1)]


def _next_in_queue(s: State) -> None:
    s.queue.pop(0)
    _begin_turn(s)


def scores(s: State) -> List[int]:
    return [score(t, x) for t, x in zip(s.tableaus, s.sanctuaries)]


def result(s: State) -> List[float]:
    """1 win, 0 loss. Ties go to the lowest region number in a tableau."""
    if not is_terminal(s):
        raise ValueError("result() called before the end of the game")
    points = scores(s)
    winner = max(range(s.players), key=lambda p: (points[p], -min(s.tableaus[p])))
    return [1.0 if p == winner else 0.0 for p in range(s.players)]


@dataclass(frozen=True)
class View:
    """What one seat knows. Built by ``view``; holds no reference to the State."""

    me: int
    players: int
    round: int
    phase: str
    tableaus: Tuple[Tuple[int, ...], ...]
    sanctuaries: Tuple[Tuple[int, ...], ...]
    hand: Tuple[int, ...]
    offer: Tuple[int, ...]
    market: Tuple[int, ...]
    known: Tuple[Tuple[int, ...], ...]   # publicly known cards in each hand
    hand_sizes: Tuple[int, ...]
    offer_sizes: Tuple[int, ...]
    removed: Tuple[int, ...]
    queue: Tuple[int, ...]

    def unseen_regions(self) -> List[int]:
        gone = set(self.hand) | set(self.market) | set(self.removed)
        for t in self.tableaus + self.known:
            gone |= set(t)
        return [r for r in REGIONS if r not in gone]

    def determinize(self, rng: random.Random) -> State:
        """A full state consistent with this view, hidden cards dealt at random."""
        s = object.__new__(State)
        s.players, s.round, s.phase = self.players, self.round, self.phase
        s.tableaus = [list(t) for t in self.tableaus]
        s.sanctuaries = [list(t) for t in self.sanctuaries]
        s.market, s.removed, s.queue = list(self.market), list(self.removed), list(self.queue)
        s.known = [list(k) for k in self.known]
        s.committed = {}
        deck = self.unseen_regions()
        rng.shuffle(deck)
        s.hands = []
        for p in range(self.players):
            if p == self.me:
                s.hands.append(list(self.hand))
            else:
                k = list(self.known[p])
                s.hands.append(k + [deck.pop() for _ in range(self.hand_sizes[p] - len(k))])
        s.region_deck = deck
        gone = set(self.offer).union(*self.sanctuaries)
        pool = [x for x in SANCTUARIES if x not in gone]
        rng.shuffle(pool)
        s.offers = [list(self.offer) if p == self.me else
                    [pool.pop() for _ in range(self.offer_sizes[p])] for p in range(self.players)]
        s.sanctuary_deck = pool
        return s


def view(s: State, player: int) -> View:
    return View(
        me=player, players=s.players, round=s.round, phase=s.phase,
        tableaus=tuple(map(tuple, s.tableaus)),
        sanctuaries=tuple(map(tuple, s.sanctuaries)),
        hand=tuple(sorted(s.hands[player])), offer=tuple(sorted(s.offers[player])),
        market=tuple(sorted(s.market)), known=tuple(tuple(sorted(k)) for k in s.known),
        hand_sizes=tuple(map(len, s.hands)), offer_sizes=tuple(map(len, s.offers)),
        removed=tuple(sorted(s.removed)), queue=tuple(s.queue),
    )
