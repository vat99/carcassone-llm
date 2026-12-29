"""Matches, the Faraway position suite, result files and the leaderboard."""
from __future__ import annotations

import glob
import json
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List, Optional

from arena.agents.llm import LLMClient
from arena.bench.carcassonne import CarcassonneGame
from arena.bench.faraway import FarawayGame
from arena.bench.llm import PROMPT_VERSION, BenchLLM
from arena.eval.rating import fit_elo
from arena.store.cache import ResponseCache
from arena.store.cost import BudgetExceeded, CostTracker

GAMES = {g.name: g for g in (CarcassonneGame(), FarawayGame())}
SUITE_PATH = os.path.join(os.path.dirname(__file__), "faraway_suite.json")


# --- one game -----------------------------------------------------------------
def play(game, agents: List, seed: int, log: Optional[list] = None) -> Dict:
    """Play ``agents[seat]`` against each other on the deck given by ``seed``."""
    for agent in agents:
        agent.reset()
    s, ply = game.new(seed), 0
    while not game.terminal(s):
        seat = game.to_act(s)
        legal = game.legal(s)
        action = agents[seat].act(game.observe(s, seat), legal)
        if log is not None:
            log.append({"seed": seed, "ply": ply, "seat": seat, "agent": agents[seat].name,
                        "action": game.action_id(action), **agents[seat].meta()})
        s = game.apply(s, action)
        ply += 1
    return {"seed": seed, "scores": game.scores(s), "result": game.result(s)}


def _seeded(game, name: str, seed: int, seat: int):
    # Its own random stream per game and seat, so no two games share luck.
    return game.make_agent(name, seed=1000 * seed + seat)


def _game_job(job) -> Dict:
    """One game between built-in agents (runs in a worker process)."""
    game_name, a, b, seed, seat = job
    game = GAMES[game_name]
    names = [a, b] if seat == 0 else [b, a]
    out = play(game, [_seeded(game, n, seed, i) for i, n in enumerate(names)], seed)
    return _row(out, b, seat)


def _row(out: Dict, opponent: str, seat: int) -> Dict:
    mine, theirs = out["scores"][seat], out["scores"][1 - seat]
    return {"opponent": opponent, "seed": out["seed"], "seat": seat,
            "result": out["result"][seat], "score": mine, "opponent_score": theirs}


# --- matches --------------------------------------------------------------------
def match(game_name: str, agent: str, opponents: List[str], seeds: List[int], workers: int = 4) -> List[Dict]:
    """Built-in ``agent`` against each opponent, every seed from both seats."""
    jobs = [(game_name, agent, o, seed, seat) for o in opponents for seed in seeds for seat in (0, 1)]
    if workers <= 1:
        return [_game_job(j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_game_job, jobs))


def match_llm(game_name: str, client: LLMClient, opponents: List[str], seeds: List[int],
              cache: Optional[ResponseCache] = None, cost: Optional[CostTracker] = None,
              workers: int = 4, trace_path: Optional[str] = None, name: Optional[str] = None):
    """A model against each opponent. Returns ``(rows, decisions, stopped)``.

    Only finished pairs (same seed, both seats) are returned, so a run that
    stops early on its budget is still balanced.
    """
    game = GAMES[game_name]
    jobs = [(o, seed, seat) for o in opponents for seed in seeds for seat in (0, 1)]

    def one(job):
        opponent, seed, seat = job
        me = BenchLLM(game, client, cache=cache, cost=cost, name=name)
        me.seed = 1000 * seed + seat
        agents = [me, me]
        agents[1 - seat] = _seeded(game, opponent, seed, 1 - seat)
        log: List[dict] = []
        out = play(game, agents, seed, log)
        return job, _row(out, opponent, seat), [d for d in log if d["seat"] == seat]

    done, stopped = {}, None
    pool = ThreadPoolExecutor(max(1, workers))
    futures = [pool.submit(one, j) for j in jobs]
    try:
        for f in as_completed(futures):
            try:
                job, row, log = f.result()
            except BudgetExceeded as exc:
                stopped = stopped or str(exc)
                for other in futures:
                    other.cancel()
                break
            done[job] = (row, log)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    for f, job in zip(futures, jobs):  # games that finished while we were stopping
        if job not in done and f.done() and not f.cancelled() and f.exception() is None:
            done[job] = f.result()[1:]
    keep = [j for j in jobs if (j[0], j[1], 0) in done and (j[0], j[1], 1) in done]
    if trace_path:
        os.makedirs(os.path.dirname(os.path.abspath(trace_path)), exist_ok=True)
        with open(trace_path, "w", encoding="utf-8") as fh:
            for job in jobs:
                for d in done.get(job, (None, []))[1]:
                    fh.write(json.dumps({"game": game_name, "opponent": job[0], **d}) + "\n")
    return [done[j][0] for j in keep], [d for j in keep for d in done[j][1]], stopped


# --- statistics -------------------------------------------------------------------
def summarize(rows: List[Dict], rounds: int = 2000) -> Dict[str, Dict]:
    """Per opponent: win rate and margin with 95% intervals.

    The interval resamples seeds, not games: the two games of a seed share a
    deck and are not independent.
    """
    out = {}
    by_opponent = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_opponent[r["opponent"]][r["seed"]].append(r)
    for opponent, pairs in by_opponent.items():
        games = [r for p in pairs.values() for r in p]
        wins = [sum(r["result"] for r in p) / len(p) for p in pairs.values()]
        margins = [sum(r["score"] - r["opponent_score"] for r in p) / len(p) for p in pairs.values()]
        n = len(wins)
        rng = random.Random(0)
        picks = [[rng.randrange(n) for _ in range(n)] for _ in range(rounds)]

        def interval(values):
            means = sorted(sum(values[i] for i in pick) / n for pick in picks)
            return [round(means[int(0.025 * rounds)], 3), round(means[int(0.975 * rounds) - 1], 3)]

        out[opponent] = {
            "games": len(games), "win_rate": round(sum(wins) / n, 3), "win_rate_95": interval(wins),
            "margin": round(sum(margins) / n, 2), "margin_95": interval(margins),
            "mean_score": round(sum(r["score"] for r in games) / len(games), 1),
        }
    return out


def decision_stats(decisions: List[Dict]) -> Dict:
    asked = [d for d in decisions if d.get("asked")]
    n = len(asked)
    return {
        "decisions": n,
        "first_reply_valid": round(sum(not d["bad_replies"] for d in asked) / n, 4) if n else None,
        "failed": round(sum(d["failed"] for d in asked) / n, 4) if n else None,
        "bad_replies": dict(Counter(c for d in asked for c in d["bad_replies"])),
        "input_tokens": sum(d["input_tokens"] for d in asked),
        "output_tokens": sum(d["output_tokens"] for d in asked),
    }


# --- position suite (Faraway) -------------------------------------------------------
def rebuild(position: Dict):
    game = GAMES["faraway"]
    s = game.new(position["seed"])
    for a in position["path"]:
        s = game.apply(s, a)
    return s


def _reference(job):
    """Two independent halves of the reference search, to measure its noise."""
    position, sims = job
    game = GAMES["faraway"]
    s = rebuild(position)
    legal, v = game.legal(s), game.observe(s, game.to_act(s))
    halves = [game.make_agent(f"mc{sims}", seed=k).values(v, legal) for k in (101, 202)]
    values = {str(a): round((halves[0][a] + halves[1][a]) / 2, 3) for a in legal}
    agree = max(legal, key=halves[0].get) == max(legal, key=halves[1].get)
    return {**position, "phase": s.phase, "round": s.round, "values": values, "halves_agree": agree}


def build_suite(n: int, sims: int, min_spread: float = 2.0, base_seed: int = 900_000, workers: int = 4) -> Dict:
    """Sample decisions from mixed-strength games and attach reference values.

    A position is kept if the best and worst options differ by at least
    ``min_spread`` fame. Seeds start at 900000 so suite decks never appear in
    ordinary matches.
    """
    game, rng = GAMES["faraway"], random.Random(base_seed)
    found = []
    seed = base_seed
    while len(found) < 2 * n:
        agents = [game.make_agent(rng.choice(["greedy", "heuristic", "mc20"]), seed=seed + i) for i in (0, 1)]
        s, path, spots = game.new(seed), [], []
        while not game.terminal(s):
            legal = game.legal(s)
            if len(legal) > 1:
                spots.append(list(path))
            seat = game.to_act(s)
            a = agents[seat].act(game.observe(s, seat), legal)
            path.append(a)
            s = game.apply(s, a)
        # One position per game keeps positions independent.
        found.append({"seed": seed, "path": rng.choice(spots)})
        seed += 1
    with ProcessPoolExecutor(workers) as pool:
        scored = list(pool.map(_reference, [(p, sims) for p in found]))
    kept = [p for p in scored if max(p["values"].values()) - min(p["values"].values()) >= min_spread][:n]
    return {"meta": {"game": "faraway", "sims": 2 * sims, "sampled": len(found), "positions": len(kept),
                     "halves_agree": round(sum(p["halves_agree"] for p in kept) / len(kept), 3)},
            "positions": kept}


def load_suite(path: str = SUITE_PATH) -> Dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def run_suite(agent_for, suite: Dict, workers: int = 1) -> Dict:
    """Mean fame given up per decision against the reference values."""
    game = GAMES["faraway"]

    def one(item):
        i, p = item
        s = rebuild(p)
        agent = agent_for(i)
        agent.reset()
        a = agent.act(game.observe(s, game.to_act(s)), game.legal(s))
        best = max(p["values"].values())
        return {"phase": p["phase"], "loss": best - p["values"][str(a)],
                "best": p["values"][str(a)] == best, "meta": agent.meta()}

    with ThreadPoolExecutor(max(1, workers)) as pool:
        rows = list(pool.map(one, enumerate(suite["positions"])))
    rng, n = random.Random(0), len(rows)
    losses = [r["loss"] for r in rows]
    means = sorted(sum(rng.choice(losses) for _ in range(n)) / n for _ in range(2000))
    phases = {ph: [r["loss"] for r in rows if r["phase"] == ph] for ph in sorted({r["phase"] for r in rows})}
    out = {"positions": n, "fame_lost_per_decision": round(sum(losses) / n, 2),
           "fame_lost_95": [round(means[50], 2), round(means[1949], 2)],
           "best_move_rate": round(sum(r["best"] for r in rows) / n, 3),
           "by_phase": {ph: round(sum(x) / len(x), 2) for ph, x in phases.items()}}
    if any(r["meta"].get("asked") for r in rows):
        out["replies"] = decision_stats([r["meta"] for r in rows])
    return out


# --- result files and leaderboard ------------------------------------------------------
def save_result(out_dir: str, record: Dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    slug = re.sub(r"[^\w.-]+", "_", record["agent"])
    path = os.path.join(out_dir, f"{record['game']}_{record['kind']}_{slug}_{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"prompt_version": PROMPT_VERSION, "created": stamp, **record}, fh, indent=1)
        fh.write("\n")
    return path


def leaderboard(out_dir: str) -> str:
    """Markdown tables rebuilt from every result file in ``out_dir``."""
    records = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        with open(path, encoding="utf-8") as fh:
            records.append(json.load(fh))
    if not records:
        return f"No result files in {out_dir}."
    if len({r["prompt_version"] for r in records}) > 1:
        raise SystemExit("These results mix prompt versions and cannot be compared. Move the old ones away.")
    text = []
    for name, game in GAMES.items():
        # The same agent, opponent, seed and seat counts once, however often it was run.
        rows = {}
        for r in records:
            if r["game"] == name and r["kind"] == "match":
                for g in r["rows"]:
                    rows[(r["agent"], g["opponent"], g["seed"], g["seat"])] = g
        if rows:
            elo_rows = [(a, o, g["result"]) for (a, o, _, _), g in rows.items()]
            players = {x for a, o, _ in elo_rows for x in (a, o)}
            anchor = game.anchor if game.anchor in players else sorted(players)[0]
            elo = fit_elo(elo_rows, anchor=anchor, anchor_rating=1000)
            valid = {r["agent"]: r["replies"]["first_reply_valid"] for r in records
                     if r["game"] == name and r["kind"] == "match" and r.get("replies")}
            points = defaultdict(list)
            for (a, o, _, _), g in rows.items():
                points[a].append(g["score"])
                points[o].append(g["opponent_score"])
            text += [f"## {name.capitalize()}", "", f"Elo, with `{anchor}` fixed at 1000.", "",
                     "| Agent | Elo | Games | Mean score | Valid first reply |", "|---|---:|---:|---:|---:|"]
            for p in sorted(players, key=lambda p: -elo[p]):
                v = f"{valid[p]:.1%}" if valid.get(p) is not None else "n/a"
                text.append(f"| {p} | {elo[p]:.0f} | {len(points[p])} | {sum(points[p]) / len(points[p]):.1f} | {v} |")
            text += ["", "| Pairing | Games | Win rate (95% CI) | Margin (95% CI) |", "|---|---:|---:|---:|"]
            for a in sorted({k[0] for k in rows}, key=lambda p: -elo[p]):
                mine = [g for k, g in rows.items() if k[0] == a]
                for o, m in summarize(mine).items():
                    (l1, h1), (l2, h2) = m["win_rate_95"], m["margin_95"]
                    text.append(f"| {a} vs {o} | {m['games']} | {m['win_rate']:.0%} ({l1:.0%} to {h1:.0%}) "
                                f"| {m['margin']:+.1f} ({l2:+.1f} to {h2:+.1f}) |")
            text.append("")
        suites = {r["agent"]: r["suite"] for r in records if r["game"] == name and r["kind"] == "suite"}
        if suites:
            text += [f"### {name.capitalize()} position suite", "",
                     "| Agent | Fame lost per decision (95% CI) | Best move found |", "|---|---:|---:|"]
            for a, x in sorted(suites.items(), key=lambda kv: kv[1]["fame_lost_per_decision"]):
                lo, hi = x["fame_lost_95"]
                text.append(f"| {a} | {x['fame_lost_per_decision']:.2f} ({lo:.2f} to {hi:.2f}) | {x['best_move_rate']:.0%} |")
            text.append("")
    return "\n".join(text)
