# Carcassonne and Faraway benchmark

Measures how well a language model plays two board games by their Board Game Arena rules. It runs
locally and never connects to Board Game Arena.

```mermaid
flowchart LR
    S[Seeded deck] --> E[Game engine]
    E -->|only what this player may see| P[Text prompt<br/>with numbered moves]
    P --> M[Model]
    M -->|MOVE: 7| C{Valid?}
    C -->|yes| E
    C -->|no, up to 2 retries| P
    C -->|still no| R[Random legal move,<br/>counted as a failure]
    R --> E
    E --> F[Final scores]
    F --> L[Win rate, margin,<br/>Elo, cost]
```

| | Carcassonne | Faraway |
|---|---|---|
| Tests | Spatial planning on a shared board | Planning backwards, hidden choices |
| Model decisions per game | about 55 | about 19 |
| Default opponents | `planner50`, `planner` | `heuristic`, `mc50` |
| Other built-in players | `random`, `greedy`, `heuristic`, `mctsN` | `random`, `greedy`, `mcN` |
| Rules | [`RULES.md`](../../RULES.md) | [`RULES_FARAWAY.md`](../../RULES_FARAWAY.md) |

## Run it

```bash
pip install -r requirements.txt anthropic
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Start with the position suite. It needs 100 replies and no full games:

```bash
python -m arena.bench suite --agent claude-opus-5-6 --effort medium --budget 5
```

Then play games. `--seeds 10` means 10 decks per opponent, each played from both seats:

```bash
python -m arena.bench play --game faraway --agent claude-opus-5-6 --effort medium --seeds 10 --budget 20
python -m arena.bench play --game carcassonne --agent claude-opus-5-6 --effort medium --seeds 10 --budget 50
python -m arena.bench report
```

`--agent` also takes a built-in player, which is free. To read exactly what a model sees:

```bash
python -m arena.bench prompt --game faraway --ply 12
```

The run stops when `--budget` is reached and keeps the finished pairs of games. Every reply is cached
in `results/replies.sqlite`, so running the same command again with a larger budget continues where it
stopped. Its reported cost covers new replies only. Every prompt and reply is written to `results/traces/`.

## What is measured

- **Win rate and margin** against each opponent. Both seats play the same deck, and the 95%
  intervals resample decks, not games, because the two games on a deck are related.
- **Elo** within each game, with `heuristic` fixed at 1000. The two games have separate scales.
- **Fame lost per decision** on 100 fixed Faraway positions, against a search of 1,000 samples per
  move. Two independent halves of that search agree on the best move in 98% of the positions.
- **Valid first reply**: how often the first answer names an available option.

## Baselines

### Carcassonne

Elo, with `heuristic` fixed at 1000.

| Agent | Elo | Games | Mean score |
|---|---:|---:|---:|
| planner | 1886 | 100 | 87.3 |
| planner50 | 1586 | 100 | 57.1 |
| heuristic | 1000 | 300 | 29.2 |
| greedy | 811 | 100 | 21.6 |
| random | 729 | 100 | 19.4 |

| Pairing | Games | Win rate (95% CI) | Margin (95% CI) |
|---|---:|---:|---:|
| planner vs planner50 | 50 | 86% (75% to 95%) | +29.6 (+21.3 to +37.5) |
| planner vs heuristic | 50 | 100% (100% to 100%) | +63.0 (+55.6 to +70.6) |
| planner50 vs heuristic | 50 | 98% (94% to 100%) | +29.7 (+24.5 to +35.0) |
| heuristic vs random | 100 | 83% (76% to 90%) | +11.0 (+8.9 to +13.1) |
| heuristic vs greedy | 100 | 75% (67% to 83%) | +8.9 (+6.7 to +11.2) |

### Faraway

Elo, with `heuristic` fixed at 1000.

| Agent | Elo | Games | Mean score |
|---|---:|---:|---:|
| mc200 | 1345 | 80 | 69.2 |
| mc50 | 1310 | 180 | 68.0 |
| heuristic | 1000 | 500 | 49.8 |
| greedy | 908 | 200 | 42.6 |
| random | 529 | 200 | 26.9 |

| Pairing | Games | Win rate (95% CI) | Margin (95% CI) |
|---|---:|---:|---:|
| mc200 vs mc50 | 80 | 55% (45% to 65%) | +2.7 (-0.5 to +6.2) |
| mc50 vs heuristic | 100 | 86% (79% to 92%) | +20.2 (+16.7 to +23.5) |
| heuristic vs random | 200 | 94% (91% to 97%) | +23.7 (+21.5 to +26.0) |
| heuristic vs greedy | 200 | 63% (56% to 70%) | +6.8 (+4.4 to +9.1) |

### Faraway position suite

| Agent | Fame lost per decision (95% CI) | Best move found |
|---|---:|---:|
| mc200 | 0.04 (0.01 to 0.08) | 93% |
| mc50 | 0.18 (0.07 to 0.29) | 86% |
| mc20 | 0.42 (0.21 to 0.68) | 82% |
| heuristic | 1.78 (1.28 to 2.33) | 57% |
| greedy | 2.28 (1.72 to 2.87) | 52% |
| random | 3.84 (3.00 to 4.77) | 35% |

## Limits

- The suite's reference search belongs to the same family as the `mcN` players, so `mcN` suite scores
  flatter those players. Compare models with each other there, and use full games to compare with `mcN`.
- `planner` is a strong opponent for this repository, not an expert human. It has never been
  measured against people.
- 10 decks give wide intervals. Use 50 or more before calling two close models different.
- A model without a price in `arena/store/cost.py` is rejected, because the budget could not be enforced.
- No fallback model is used when a model refuses. The refusal counts as a failed decision, since a
  score has to belong to the model being tested.
- Changing a prompt means raising `PROMPT_VERSION` in `llm.py`. The report refuses to mix versions.
