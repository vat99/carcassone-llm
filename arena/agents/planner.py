"""Planner: chooses the tile and the meeple together by judging the position.

For every tile placement it tries every meeple reply and keeps the best
resulting position. A position is worth the points already scored, plus what
each claimed feature is expected to bring, plus a value for meeples in hand.
It never looks at the order of the deck, only at how many tiles are left.
"""
from __future__ import annotations

import random
from typing import List, Optional

from arena.agents.base import Agent
from arena.agents.heuristic import HeuristicAgent
from arena.core import engine
from wingedsheep.carcassonne.objects.actions.tile_action import TileAction
from wingedsheep.carcassonne.objects.meeple_type import MeepleType
from wingedsheep.carcassonne.objects.side import Side
from wingedsheep.carcassonne.objects.terrain_type import TerrainType
from wingedsheep.carcassonne.utils.city_util import CityUtil
from wingedsheep.carcassonne.utils.farm_util import FarmUtil
from wingedsheep.carcassonne.utils.points_collector import PointsCollector
from wingedsheep.carcassonne.utils.road_util import RoadUtil

#: Value of holding n meeples. The first ones matter most.
IN_HAND = (0.0, 4.0, 7.0, 9.0, 10.5, 11.5, 12.3, 13.0)
#: Chance that one open edge gets closed, when plenty of tiles are left.
CLOSE = {"city": 0.72, "road": 0.85}


def _holes(state, positions, util) -> int:
    """Empty cells that must be filled before the feature can close."""
    cells = set()
    for p in positions:
        c = util.opposite_edge(p).coordinate
        if state.get_tile(c.row, c.column) is None:
            cells.add((c.row, c.column))
    return len(cells)


def evaluate(state, me: int) -> float:
    """Expected final margin for ``me``."""
    value = [float(s) for s in state.scores]
    if engine.is_terminal(state):
        return value[me] - value[1 - me]
    left = len(state.deck) + 1
    done = set()
    for player in range(2):
        value[player] += IN_HAND[state.meeples[player]] * min(1.0, left / 25)
        for m in state.placed_meeples[player]:
            if m in done:
                continue
            w = m.coordinate_with_side
            tile = state.board[w.coordinate.row][w.coordinate.column]
            if m.meeple_type == MeepleType.FARMER:
                farm = FarmUtil.find_farm_by_coordinate(state, w)
                groups = FarmUtil.find_meeples(state, farm)
                cities = set()
                for f in farm.farmer_connections_with_coordinate:
                    cities.update(CityUtil.find_cities(state, f.coordinate, f.farmer_connection.city_sides))
                worth = 0.0
                for city in cities:
                    if city.finished:
                        worth += 3
                    else:
                        worth += 3 * _chance("city", _holes(state, city.city_positions, CityUtil), left)
            elif w.side == Side.CENTER:
                groups = [[m] if p == player else [] for p in range(2)]
                n = PointsCollector.chapel_or_flowers_points(state, w.coordinate)
                worth = n + (9 - n) * min(1.0, left / (6 * (9 - n)))
            elif tile.get_type(w.side) == TerrainType.CITY:
                city = CityUtil.find_city(state, w)
                groups = CityUtil.find_meeples(state, city)
                worth = PointsCollector.count_city_points(state, city)
                worth += (worth + 2) * _chance("city", _holes(state, city.city_positions, CityUtil), left)
            else:
                road = RoadUtil.find_road(state, w)
                groups = RoadUtil.find_meeples(state, road)
                worth = PointsCollector.count_road_points(state, road)
                worth += 2 * _chance("road", _holes(state, road.road_positions, RoadUtil), left)
            for g in groups:
                done.update(g)
            for p in PointsCollector.get_winning_players([len(g) for g in groups]):
                value[p] += worth
    return value[me] - value[1 - me]


def _chance(kind: str, holes: int, left: int) -> float:
    return CLOSE[kind] ** holes * min(1.0, left / (8 * holes)) if holes else 1.0


class PlannerAgent(Agent):
    """``share`` below 1 gives a weaker player: that share of its decisions is
    planned and the rest are left to the simple heuristic agent."""

    def __init__(self, seed: Optional[int] = None, name: str = "planner", share: float = 1.0):
        super().__init__(name=name)
        self._seed = seed
        self._share = share
        self._simple = HeuristicAgent(seed=seed)
        self._rng = random.Random(seed)

    def reset(self) -> None:
        super().reset()
        if self._seed is not None:
            self._rng = random.Random(self._seed)
        self._simple.reset()

    def _value(self, state, action, me: int) -> float:
        after = engine.apply_action(state, action)
        if isinstance(action, TileAction):
            return max(evaluate(engine.apply_action(after, a), me) for a in engine.legal_actions(after))
        return evaluate(after, me)

    def act(self, state, legal_actions: List):
        if len(legal_actions) == 1:
            return legal_actions[0]
        if self._share < 1 and self._rng.random() >= self._share:
            return self._simple.act(state, legal_actions)
        me = state.current_player
        values = [self._value(state, a, me) for a in legal_actions]
        best = max(values)
        return self._rng.choice([a for a, v in zip(legal_actions, values) if v == best])
