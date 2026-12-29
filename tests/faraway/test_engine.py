import random

import pytest

from arena.faraway import engine as fw
from arena.faraway.agents import make_agent
from arena.faraway.cards import ICONS, REGIONS, SANCTUARIES


def _random_game(seed, players=2, check=None):
    rng = random.Random(seed)
    s = fw.new_game(seed, players)
    while not fw.is_terminal(s):
        if check:
            check(s)
        fw.advance(s, rng.choice(fw.legal_actions(s)))
    return s


def test_card_counts():
    assert sorted(REGIONS) == list(range(1, 69))
    assert len(SANCTUARIES) == 45
    colours = [c.color for c in REGIONS.values()]
    assert {c: colours.count(c) for c in set(colours)} == {
        "red": 17, "green": 17, "blue": 17, "yellow": 17}


def test_scoring_runs_right_to_left():
    # 9: blue, 5 fame. 39: red, night, stone, thistle; 9 fame, needs 2 chimeras.
    # 1: red, stone, chimera. 23: red, night, stone, chimera; 10 per colour set.
    # Played 39 first: both chimeras are visible by the time it is revealed.
    assert fw.score_breakdown([39, 1, 23, 9], []) == ([9, 0, 0, 5], [])
    # Played 39 last: it is revealed first and sees none.
    assert fw.score_breakdown([1, 23, 9, 39], []) == ([0, 0, 5, 0], [])


def test_colour_sets_and_region_counts_itself():
    colour = {c: next(r for r in REGIONS if REGIONS[r].color == c and r not in (18, 23, 35, 43))
              for c in ("red", "blue", "yellow")}
    # 18 is green and scores 10 per red+green+blue+yellow set.
    regions, _ = fw.score_breakdown([18, colour["red"], colour["blue"], colour["yellow"]], [])
    assert regions[0] == 10
    regions, _ = fw.score_breakdown([18, colour["red"], colour["blue"]], [])
    assert regions[0] == 0


def test_sanctuary_icons_help_every_region_and_score_last():
    wild = next(i for i, x in SANCTUARIES.items() if x.icons[ICONS.index("chimera")] == 1)
    assert fw.score_breakdown([39, 1], [])[0][0] == 0      # one chimera only
    assert fw.score_breakdown([39, 1], [wild])[0][0] == 9  # the sanctuary brings the second


@pytest.mark.parametrize("players", [2, 3, 4, 5, 6])
def test_cards_are_conserved(players):
    def check(s):
        regions = [r for part in (s.tableaus, s.hands) for x in part for r in x]
        assert sorted(regions + s.market + s.region_deck + s.removed) == list(range(1, 69))
        extras = [r for part in (s.sanctuaries, s.offers) for x in part for r in x]
        assert sorted(extras + s.sanctuary_deck) == list(range(1, 46))

    for seed in range(10):
        s = _random_game(seed, players, check)
        assert all(len(t) == 8 for t in s.tableaus)
        assert sum(fw.result(s)) == 1


def test_sanctuaries_are_found_only_on_a_higher_number():
    for seed in range(30):
        s = fw.new_game(seed)
        while not fw.is_terminal(s):
            before = s.copy()
            fw.advance(s, fw.legal_actions(s)[0])
            if before.phase == fw.PLAY and s.phase != fw.PLAY:
                for p in range(2):
                    t = s.tableaus[p]
                    found = len(t) > 1 and t[-1] > t[-2]
                    want = 1 + fw.clues(t, s.sanctuaries[p]) if found else 0
                    assert len(s.offers[p]) == want


def test_exploration_goes_lowest_number_first():
    s = fw.new_game(4)
    a, b = s.hands[0][0], s.hands[1][0]
    fw.advance(fw.advance(s, a), b)
    assert s.to_act == (0 if a < b else 1)


def test_tie_goes_to_the_lowest_region():
    # Regions 1 and 2 have no quest, so both players score nothing.
    s = _random_game(0)
    s.tableaus, s.sanctuaries = [[2], [1]], [[], []]
    assert fw.scores(s) == [0, 0]
    assert fw.result(s) == [0.0, 1.0]


def test_view_hides_everything_hidden():
    """States that differ only in hidden cards must look identical to a seat."""
    rng = random.Random(1)
    for seed in range(40):
        s = fw.new_game(seed)
        for _ in range(rng.randrange(35)):
            if not fw.is_terminal(s):
                fw.advance(s, rng.choice(fw.legal_actions(s)))
        if fw.is_terminal(s):
            continue
        me = s.to_act
        v = fw.view(s, me)
        other = v.determinize(random.Random(seed))
        assert fw.view(other, me) == v
        dealt = [r for x in other.tableaus + other.hands for r in x]
        assert sorted(dealt + other.market + other.region_deck + other.removed) == list(range(1, 69))


def test_view_does_not_reveal_that_the_other_seat_has_chosen():
    s = fw.new_game(2)
    first = fw.view(s, 1)
    fw.advance(s, s.hands[0][0])
    assert s.to_act == 1 and fw.view(s, 1) == first


def test_illegal_cards_are_rejected():
    s = fw.new_game(0)
    with pytest.raises(ValueError):
        fw.advance(s, s.hands[1][0])


def _winrate(a, b, seeds):
    wins = 0
    for seed in seeds:
        for seat in (0, 1):
            names = (a, b) if seat == 0 else (b, a)
            agents = [make_agent(n, seed=seed * 2 + i) for i, n in enumerate(names)]
            s = fw.new_game(seed)
            while not fw.is_terminal(s):
                p = s.to_act
                fw.advance(s, agents[p].act(fw.view(s, p), fw.legal_actions(s)))
            wins += fw.result(s)[seat]
    return wins / (2 * len(seeds))


def test_baselines_are_ordered():
    assert _winrate("greedy", "random", range(60)) > 0.7
    assert _winrate("heuristic", "greedy", range(100)) > 0.55
    assert _winrate("mc20", "heuristic", range(15)) > 0.65
