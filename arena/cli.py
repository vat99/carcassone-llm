"""Command-line entrypoints for the arena.

    python -m arena.cli soak        -n 10000 -w 4
    python -m arena.cli ladder      --sims 40 --seeds 3
    python -m arena.cli build-suite --games 20 --sims 1600 --out suite.json
    python -m arena.cli eval-suite  --suite suite.json --agent greedy
"""
from __future__ import annotations

import argparse
import json


def _agent(name: str):
    from arena.agents.random_agent import RandomAgent
    from arena.agents.greedy import GreedyAgent
    from arena.agents.heuristic import HeuristicAgent
    from arena.agents.mcts import MCTSAgent

    if name == "random":
        return RandomAgent(seed=0, name="random")
    if name == "greedy":
        return GreedyAgent(seed=0, name="greedy")
    if name == "heuristic":
        return HeuristicAgent(seed=0, name="heuristic")
    if name.startswith("mcts"):
        sims = int(name[4:]) if name[4:] else 400
        return MCTSAgent(simulations=sims, seed=0, name=name)
    raise SystemExit(f"unknown agent: {name}")


def cmd_soak(args):
    from arena.runner.soak import run_soak

    print(json.dumps(run_soak(n_games=args.games, workers=args.workers), indent=2))


def cmd_ladder(args):
    from arena.runner.tournament import round_robin

    agents = [_agent(n) for n in args.agents]
    res = round_robin(agents, seeds=list(range(args.seeds)), anchor=args.anchor)
    print("leaderboard (name, rating, +/-2rd):")
    for name, rating, rd in res["leaderboard"]:
        print(f"  {name:14s} {rating:8.1f}  +/- {2 * rd:5.1f}")


def cmd_build_suite(args):
    from arena.eval.suite import build_suite, save_suite

    def progress(done, total):
        if done % 10 == 0 or done == total:
            print(f"  scored {done}/{total}", flush=True)

    suite = build_suite(n_games=args.games, simulations=args.sims, progress=progress)
    save_suite(suite, args.out)
    print(json.dumps(suite["meta"], indent=2))
    print(f"wrote {args.out}")


def cmd_eval_suite(args):
    from arena.eval.suite import load_suite
    from arena.runner.positions import evaluate_agent_on_suite

    suite = load_suite(args.suite)
    positions = suite.get("dev", []) + (suite.get("train", []) if args.split == "all" else [])
    if args.split in ("train", "dev", "test"):
        positions = suite.get(args.split, [])
    res = evaluate_agent_on_suite(_agent(args.agent), positions)
    print(json.dumps(res, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="arena")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("soak", help="random-vs-random soak / conformance run")
    p.add_argument("-n", "--games", type=int, default=10_000)
    p.add_argument("-w", "--workers", type=int, default=4)
    p.set_defaults(func=cmd_soak)

    p = sub.add_parser("ladder", help="round-robin rating ladder")
    p.add_argument("--agents", nargs="+",
                   default=["random", "greedy", "heuristic", "mcts40"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--anchor", default="random")
    p.set_defaults(func=cmd_ladder)

    p = sub.add_parser("build-suite", help="build a position suite with reference values")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--sims", type=int, default=1600)
    p.add_argument("--out", default="suite.json")
    p.set_defaults(func=cmd_build_suite)

    p = sub.add_parser("eval-suite", help="score an agent on a suite (value loss)")
    p.add_argument("--suite", required=True)
    p.add_argument("--agent", default="greedy")
    p.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    p.set_defaults(func=cmd_eval_suite)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()
