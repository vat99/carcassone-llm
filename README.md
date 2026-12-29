
# carcassonne
Carcassonne implementation in python

![Example game](https://github.com/wingedsheep/carcassonne/blob/master/example_game.gif)

## AI benchmark: Carcassonne and Faraway

This repo measures how well language models play **Carcassonne** and **Faraway** by their Board Game
Arena rules. See [`arena/bench/README.md`](arena/bench/README.md) for how it works, how to test a
model, and baseline results.

```bash
pip install -r requirements.txt pytest pytest-xdist
python -m pytest tests -q -n 4
python -m arena.bench play --game faraway --agent heuristic --seeds 20
python -m arena.bench report
```

The Carcassonne research tools underneath (prompt variants, rating ladders, position suites) are
described in [`arena/README.md`](arena/README.md).

### Cookbook

New here? Start with the **[cookbook](cookbook/README.md)**: seven self-contained,
runnable recipes that build an LLM Carcassonne agent end to end (wrap the engine →
baselines → observations & output contract → a Claude agent → evaluation → prompt
sweeps → the two-game benchmark). Each ships as a runnable script and a narrative notebook, and runs fully
offline (no API key) with a one-line swap to live Claude.

```bash
PYTHONPATH=. python cookbook/01_engine_as_a_value.py
```

## Features

* Tilesets 
    * Base game
    * The river
    * Inns and cathedrals
* Abbots
* Farmers

## Installation

* Clone the project
* Go to the project folder
* Run: 

	    pip install .

You can now use the API in other projects.

## API

Code example for a game with two players

    import random  
	from typing import Optional  
	  
	from wingedsheep.carcassonne.carcassonne_game import CarcassonneGame  
	from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState  
	from wingedsheep.carcassonne.objects.actions.action import Action  
	from wingedsheep.carcassonne.tile_sets.supplementary_rules import SupplementaryRule  
	from wingedsheep.carcassonne.tile_sets.tile_sets import TileSet  
	   
	game = CarcassonneGame(  
		players=2,  
		tile_sets=[TileSet.BASE, TileSet.THE_RIVER, TileSet.INNS_AND_CATHEDRALS],  
		supplementary_rules=[SupplementaryRule.ABBOTS, SupplementaryRule.FARMERS]  
	)  
	  
	while not game.is_finished():  
	    player: int = game.get_current_player()  
	    valid_actions: [Action] = game.get_possible_actions()  
	    action: Optional[Action] = random.choice(valid_actions)  
	    if action is not None:  
	        game.step(player, action)  
	    game.render() 
