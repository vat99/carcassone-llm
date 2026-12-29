"""Benchmark command line. Start with ``python -m arena.bench --help``."""
from __future__ import annotations

import argparse
import json
import os
import sys

from arena.bench import run
from arena.bench.llm import BenchLLM
from arena.store.cache import ResponseCache
from arena.store.cost import BudgetExceeded, PRICES, CostTracker


def _is_model(agent: str) -> bool:
    return agent.startswith("claude-")


def _label(args) -> str:
    return f"{args.agent}@{args.effort}" if args.effort else args.agent


def _model_setup(args):
    if args.agent not in PRICES:
        sys.exit(f"No price for {args.agent}: add it to PRICES in arena/store/cost.py, "
                 "otherwise the budget guard cannot work.")
    from arena.agents.clients import AnthropicClient

    client = AnthropicClient(args.agent, effort=args.effort)
    return client, ResponseCache(os.path.join(args.out, "replies.sqlite")), CostTracker(budget_usd=args.budget)


def cmd_play(args):
    game = run.GAMES[args.game]
    opponents = args.opponents or list(game.default_opponents)
    for o in opponents:
        game.make_agent(o)  # fail on a typo before spending anything
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    record = {"game": args.game, "kind": "match", "agent": _label(args)}
    if _is_model(args.agent):
        client, cache, cost = _model_setup(args)
        trace = os.path.join(args.out, "traces", f"{args.game}_{_label(args)}_{args.first_seed}.jsonl")
        rows, decisions, stopped = run.match_llm(args.game, client, opponents, seeds, cache, cost,
                                                 args.workers, trace, name=_label(args))
        record.update(replies=run.decision_stats(decisions), cost_usd=round(cost.total_usd, 4), stopped=stopped)
        if stopped:
            print(f"Stopped early: {stopped}")
    else:
        rows = run.match(args.game, args.agent, opponents, seeds, args.workers)
    if not rows:
        sys.exit("No seed was finished from both seats, so nothing was saved. "
                 "Replies are cached: raise --budget and run again.")
    record.update(summary=run.summarize(rows), rows=rows)
    print(json.dumps({k: v for k, v in record.items() if k != "rows"}, indent=1))
    print("saved", run.save_result(args.out, record))


def cmd_suite(args):
    suite = run.load_suite()
    if args.limit:
        suite["positions"] = suite["positions"][:args.limit]
    game = run.GAMES["faraway"]
    record = {"game": "faraway", "kind": "suite", "agent": _label(args)}
    if _is_model(args.agent):
        client, cache, cost = _model_setup(args)

        def agent_for(i):
            a = BenchLLM(game, client, cache=cache, cost=cost, name=_label(args))
            a.seed = i
            return a
        try:
            record["suite"] = run.run_suite(agent_for, suite, args.workers)
        except BudgetExceeded as exc:
            sys.exit(f"Stopped: {exc}\nReplies so far are cached: raise --budget and run again.")
        record["cost_usd"] = round(cost.total_usd, 4)
    else:
        record["suite"] = run.run_suite(lambda i: game.make_agent(args.agent, seed=i), suite)
    print(json.dumps(record, indent=1))
    print("saved", run.save_result(args.out, record))


def cmd_prompt(args):
    """Print a real prompt, to check what a model sees."""
    game = run.GAMES[args.game]
    s, guide = game.new(args.seed), game.make_agent("heuristic")
    for _ in range(args.ply):
        s = game.apply(s, guide.act(game.observe(s, game.to_act(s)), game.legal(s)))
    me = BenchLLM(game, _NoClient())
    print(me.system_prompt)
    print("\n" + "-" * 72 + "\n")
    print(game.prompt(game.observe(s, game.to_act(s)), game.legal(s))[0])


class _NoClient:
    model = "none"
    cache_id = ""


def cmd_build_suite(args):
    suite = run.build_suite(args.positions, args.sims, workers=args.workers)
    with open(run.SUITE_PATH, "w", encoding="utf-8") as fh:
        head = json.dumps(suite["meta"])
        fh.write('{"meta": ' + head + ',\n"positions": [\n'
                 + ",\n".join(json.dumps(p) for p in suite["positions"]) + "\n]}\n")
    print(json.dumps(suite["meta"]))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m arena.bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, func, help):
        p = sub.add_parser(name, help=help)
        p.set_defaults(func=func)
        return p

    def agent_args(p):
        p.add_argument("--agent", required=True, help="a built-in agent, or a Claude model id")
        p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
        p.add_argument("--budget", type=float, default=5.0, help="hard stop in USD (models only)")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--out", default="results")

    p = add("play", cmd_play, "play full games, every seed from both seats")
    p.add_argument("--game", required=True, choices=sorted(run.GAMES))
    p.add_argument("--opponents", nargs="+")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=0)
    agent_args(p)

    p = add("suite", cmd_suite, "score single Faraway decisions (cheap)")
    p.add_argument("--limit", type=int)
    agent_args(p)

    p = add("report", lambda a: print(run.leaderboard(a.out)), "leaderboard from saved results")
    p.add_argument("--out", default="results")

    p = add("prompt", cmd_prompt, "show the prompt for a position")
    p.add_argument("--game", required=True, choices=sorted(run.GAMES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ply", type=int, default=10)

    p = add("build-suite", cmd_build_suite, "rebuild the Faraway suite (changes every suite score)")
    p.add_argument("--positions", type=int, default=100)
    p.add_argument("--sims", type=int, default=2000)
    p.add_argument("--workers", type=int, default=4)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
