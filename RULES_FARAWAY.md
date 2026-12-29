# Faraway rules used by the benchmark

Base game, 2 players for all published numbers (the engine plays 2 to 6). Card facts are in
[`arena/faraway/cards.json`](arena/faraway/cards.json): 68 regions and 45 sanctuaries. They were
cross-checked between several independent card lists, and the cards those lists disagreed on were
checked against the card art. No artwork or text from the game is included.

## A round (8 in total)

1. **Play.** Everyone secretly picks a region from their hand of 3. All are revealed together and
   added to the right end of each player's row.
2. **Search.** If your new region has a higher number than your previous one, you are dealt
   1 sanctuary plus 1 per clue icon on all your cards, the new region included.
3. **Explore.** Lowest number first, each player takes one region from the face-up market
   (one card more than there are players), then keeps one of the sanctuaries they were dealt.
   There is no market in round 8.

## Scoring

Regions are turned face down and revealed from the last one played to the first. Each scores once,
when revealed, from the icons on regions revealed so far (itself included) and on all sanctuaries.
A region whose required wonders are not visible at that moment scores 0. Sanctuaries score last and
see everything. The highest total wins, and a tie goes to the player with the lowest region number.

## What a player is allowed to see

`View` in `arena/faraway/engine.py` is the only thing an agent or a prompt receives. It holds
everything public, your own hand and offer, and the regions you saw the opponent take from the
market that they have not played yet. It never says that the opponent has already chosen this round.

## Simplifications

- The advanced start (deal 5 regions, keep 3) is not implemented.
- No market is laid out for round 8, because nobody takes from it.
- If the sanctuary deck runs out, players are served in turn order. The rulebook is silent on this.
