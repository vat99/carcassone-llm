"""Determinized Monte-Carlo Tree Search agent (arena M3/M4).

Carcassonne hides the deck order, so a single perfect-information MCTS tree would
cheat by planning against the real (shuffled-but-fixed) future. Instead we run
*determinized* MCTS: at the root of every simulation we clone the current state
and reshuffle the remaining deck to a fresh random determinization, so different
simulations explore different plausible futures. Averaging over many
determinizations approximates a decision that is robust to the unknown draw
order (this is Perfect-Information-Monte-Carlo search).

Search tree
-----------
Nodes are keyed by ``action_id`` paths from the root. Because each simulation
uses a different determinization, the legal-action set at a node varies between
visits, so "untried actions" is computed against the *current* determinization
(the standard determinized/ISMCTS treatment). Each node stores its player-to-
move, a visit count ``N`` and total value ``W`` accumulated **from the root
player's perspective**. During selection we read that value from the perspective
of the node's player-to-move (identity for the root player, ``1 - v`` for the
opponent, which is correct for the win=1 / draw=0.5 / loss=0 two-player result).
The value backed up each simulation is the root player's ``result`` at the
terminal reached.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional

from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.actions.action import Action

from arena.agents.base import Agent
from arena.core import engine
from arena.core.encoding import action_id


class _Node:
    __slots__ = ("player", "N", "W", "children")

    def __init__(self, player: int):
        self.player = player  # player to move at this node's state
        self.N = 0
        self.W = 0.0  # total value from the ROOT player's perspective
        self.children: Dict[str, "_Node"] = {}

    def value_for(self, perspective_is_root: bool) -> float:
        if self.N == 0:
            return 0.0
        mean = self.W / self.N
        return mean if perspective_is_root else 1.0 - mean


class MCTSAgent(Agent):
    """Determinized MCTS over the hidden deck."""

    def __init__(
        self,
        simulations: int = 400,
        seed: Optional[int] = None,
        c: float = 1.4,
        rollout_agent: Optional[Agent] = None,
        name: Optional[str] = None,
    ):
        if name is None:
            name = f"mcts{simulations}"
        super().__init__(name=name)
        self.simulations = simulations
        self.c = c
        self.rollout_agent = rollout_agent
        self._seed = seed
        self._rng = random.Random(seed)

    def reset(self) -> None:
        super().reset()
        if self._seed is not None:
            self._rng = random.Random(self._seed)

    # --- rollout ------------------------------------------------------------
    def _rollout(self, state: CarcassonneGameState, root_player: int) -> float:
        st = state
        while not engine.is_terminal(st):
            actions = engine.legal_actions(st)
            if not actions:
                break
            if self.rollout_agent is not None:
                action = self.rollout_agent.act(st, actions)
            else:
                action = self._rng.choice(actions)
            st = engine.apply_action(st, action)
        if not engine.is_terminal(st):
            return 0.5
        return engine.result(st)[root_player]

    # --- one determinized simulation ---------------------------------------
    def _simulate(self, root: _Node, root_state: CarcassonneGameState, root_player: int) -> None:
        # Fresh determinization of the hidden deck.
        st = engine.clone(root_state)
        self._rng.shuffle(st.deck)

        node = root
        path: List[_Node] = [root]

        # Selection + expansion.
        while True:
            if engine.is_terminal(st):
                break
            actions = engine.legal_actions(st)
            if not actions:
                break
            ids = {action_id(a): a for a in actions}
            untried = [aid for aid in ids if aid not in node.children]

            if untried:
                # Expand one untried (legal under this determinization) action.
                aid = self._rng.choice(untried)
                action = ids[aid]
                st = engine.apply_action(st, action)
                child = _Node(engine.current_player(st) if not engine.is_terminal(st) else node.player)
                node.children[aid] = child
                path.append(child)
                node = child
                # Rollout from the freshly expanded node.
                value = self._rollout(st, root_player)
                for n in path:
                    n.N += 1
                    n.W += value
                return

            # All currently-legal actions are expanded: pick best by UCB1.
            perspective_is_root = node.player == root_player
            log_n = math.log(node.N + 1)
            best_aid = None
            best_score = -math.inf
            for aid in ids:
                child = node.children[aid]
                exploit = child.value_for(perspective_is_root)
                explore = self.c * math.sqrt(log_n / (child.N + 1e-9))
                score = exploit + explore
                if score > best_score:
                    best_score = score
                    best_aid = aid
            action = ids[best_aid]
            st = engine.apply_action(st, action)
            node = node.children[best_aid]
            path.append(node)

        # Reached terminal (or dead end) during selection: evaluate and backprop.
        value = self._rollout(st, root_player) if not engine.is_terminal(st) else engine.result(st)[root_player]
        for n in path:
            n.N += 1
            n.W += value

    # --- public API ---------------------------------------------------------
    def evaluate(
        self,
        state: CarcassonneGameState,
        legal_actions: Optional[List[Action]] = None,
    ) -> dict:
        if legal_actions is None:
            legal_actions = engine.legal_actions(state)
        root_player = engine.current_player(state)
        root = _Node(root_player)

        for _ in range(self.simulations):
            self._simulate(root, state, root_player)

        id_to_action = {action_id(a): a for a in legal_actions}
        values: Dict[str, float] = {}
        visits: Dict[str, int] = {}
        for aid in id_to_action:
            child = root.children.get(aid)
            if child is not None and child.N > 0:
                # Root player's perspective == current player's perspective.
                values[aid] = child.W / child.N
                visits[aid] = child.N
            else:
                values[aid] = 0.0
                visits[aid] = 0

        # Most-visited action is the recommended move; break ties by value.
        best_aid = max(id_to_action, key=lambda a: (visits[a], values[a]))

        visited_values = [values[a] for a in id_to_action if visits[a] > 0]
        if visited_values:
            value_spread = max(visited_values) - min(visited_values)
        else:
            value_spread = 0.0

        return {
            "values": values,
            "visits": visits,
            "best_action_id": best_aid,
            "value_spread": value_spread,
        }

    def act(self, state: CarcassonneGameState, legal_actions: List[Action]) -> Action:
        self.last_meta = {"simulations": self.simulations, "root_legal": len(legal_actions)}
        if len(legal_actions) == 1:
            return legal_actions[0]
        report = self.evaluate(state, legal_actions)
        id_to_action = {action_id(a): a for a in legal_actions}
        return id_to_action[report["best_action_id"]]
