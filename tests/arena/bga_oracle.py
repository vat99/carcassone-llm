"""An independent Carcassonne scorer used to check the engine.

It shares no scoring code with the engine. Features are built with union-find
over the whole board from tile geometry alone, then scored from the published
rules. It is slow and simple on purpose: agreement between two implementations
written differently is the evidence that either one is right.
"""
from collections import defaultdict

from wingedsheep.carcassonne.objects.actions.meeple_action import MeepleAction
from wingedsheep.carcassonne.objects.actions.tile_action import TileAction
from wingedsheep.carcassonne.objects.meeple_type import MeepleType

STEP = {"top": (-1, 0, "bottom"), "right": (0, 1, "left"),
        "bottom": (1, 0, "top"), "left": (0, -1, "right")}
# Half-edge -> (dr, dc, matching half-edge on the neighbour).
HALF = {"tlt": (-1, 0, "blb"), "trt": (-1, 0, "brb"),
        "trr": (0, 1, "tll"), "brr": (0, 1, "bll"),
        "brb": (1, 0, "trt"), "blb": (1, 0, "tlt"),
        "bll": (0, -1, "brr"), "tll": (0, -1, "trr")}


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            x = self.p[x]
        return x

    def join(self, a, b):
        self.p[self.find(a)] = self.find(b)


class Oracle:
    """Replays the same actions as the engine and keeps its own score."""

    def __init__(self, state):
        self.tiles = {(r, c): t for r, row in enumerate(state.board)
                      for c, t in enumerate(row) if t is not None}
        self.meeples = []  # (player, kind, cell, side)
        self.scores = [0] * state.players
        self.last = None

    # -- geometry ----------------------------------------------------------
    def _graph(self):
        uf = _UF()
        open_edges = defaultdict(int)
        for (r, c), t in self.tiles.items():
            for g in t.city:
                nodes = [("city", r, c, s.value) for s in g]
                for n in nodes:
                    uf.join(nodes[0], n)
            for k in t.road:
                ends = [("road", r, c, s.value) for s in (k.a, k.b) if s.value != "center"]
                for n in ends:
                    uf.join(ends[0], n)
            for i, f in enumerate(t.farms):
                for h in f.tile_connections:
                    uf.join(("farm", r, c, i), ("half", r, c, h.value))
                uf.find(("farm", r, c, i))
        nodes = list(uf.p)
        dangling = []
        for n in nodes:
            kind, r, c, s = n
            if kind in ("city", "road"):
                dr, dc, o = STEP[s]
                if (r + dr, c + dc) in self.tiles:
                    uf.join(n, (kind, r + dr, c + dc, o))
                else:
                    dangling.append(n)
            elif kind == "half":
                dr, dc, o = HALF[s]
                if (r + dr, c + dc) in self.tiles:
                    uf.join(n, (kind, r + dr, c + dc, o))
        for n in dangling:
            open_edges[uf.find(n)] += 1
        return uf, open_edges

    def _node(self, m):
        _, kind, (r, c), side = m
        t = self.tiles[(r, c)]
        if kind == "farmer":
            for i, f in enumerate(t.farms):
                if side in [p.value for p in f.farmer_positions]:
                    return ("farm", r, c, i)
            raise AssertionError("farmer is not on a field")
        if side == "center":
            return ("monastery", r, c, "center")
        for g in t.city:
            if side in [s.value for s in g]:
                return ("city", r, c, side)
        return ("road", r, c, side)

    def _award(self, group, points):
        count = [0] * len(self.scores)
        for m in group:
            count[m[0]] += 1
        for p, n in enumerate(count):
            if n and n == max(count):
                self.scores[p] += points

    def _ring(self, r, c):
        return sum((r + i, c + j) in self.tiles for i in (-1, 0, 1) for j in (-1, 0, 1))

    def _score(self, final):
        uf, open_edges = self._graph()
        cells = defaultdict(set)
        for n in list(uf.p):
            if n[0] in ("city", "road"):
                cells[uf.find(n)].add((n[1], n[2]))
        groups = defaultdict(list)
        for m in self.meeples:
            node = self._node(m)
            groups[node if node[0] == "monastery" else uf.find(node)].append((m, node[0]))
        for root, members in groups.items():
            group, kind = [m for m, _ in members], members[0][1]
            if kind == "monastery":
                n = self._ring(root[1], root[2])
                if n < 9 and not final:
                    continue
                pts = n
            elif kind == "farm":
                if not final:
                    continue
                cities = set()
                for (r, c), t in self.tiles.items():
                    for i, f in enumerate(t.farms):
                        if uf.find(("farm", r, c, i)) == root:
                            cities |= {uf.find(("city", r, c, s.value)) for s in f.city_sides}
                pts = 3 * sum(1 for x in cities if open_edges[x] == 0)
            else:
                done = open_edges[root] == 0
                if not done and not final:
                    continue
                pts = len(cells[root])
                if kind == "city":
                    pts += sum(1 for x in cells[root] if self.tiles[x].shield)
                    pts *= 2 if done else 1
            self._award(group, pts)
            for m in group:
                self.meeples.remove(m)

    # -- replay --------------------------------------------------------------
    def step(self, player, action, was_meeple_phase, ends_game):
        if isinstance(action, TileAction):
            self.tiles[(action.coordinate.row, action.coordinate.column)] = action.tile
            return
        if isinstance(action, MeepleAction):
            w = action.coordinate_with_side
            kind = "farmer" if action.meeple_type == MeepleType.FARMER else "normal"
            self.meeples.append((player, kind, (w.coordinate.row, w.coordinate.column), w.side.value))
        if was_meeple_phase:
            self._score(final=False)
        if ends_game:
            self._score(final=True)

    def on_board(self, player):
        return sum(1 for m in self.meeples if m[0] == player)
