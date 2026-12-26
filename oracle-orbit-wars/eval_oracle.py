"""Fixed-seed seat-swapped evaluator for ORACLE Orbit Wars agents.

Examples:
  python eval_oracle.py --games 40
  python eval_oracle.py --baseline main.py --games 40
"""
import argparse
import importlib.util
import logging
import time

from kaggle_environments import make

logging.getLogger("kaggle_environments.envs.open_spiel_env.open_spiel_env").setLevel(logging.ERROR)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reset(module):
    if hasattr(module, "reset_state"):
        module.reset_state()


def _classify_outcome(candidate_reward, opp_reward):
    if candidate_reward is None:
        return "error"
    if opp_reward is None:
        return "win"
    if candidate_reward > opp_reward:
        return "win"
    if candidate_reward < opp_reward:
        return "loss"
    return "tie"


def run_vs_builtin(module, opponent, seeds, swap_seats=True):
    wins = losses = ties = errors = 0
    started = time.perf_counter()
    for idx, seed in enumerate(seeds):
        reset(module)
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        candidate_seat = idx % 2 if swap_seats else 0
        players = (
            [lambda o, c=None: module.agent(o, c), opponent]
            if candidate_seat == 0
            else [opponent, lambda o, c=None: module.agent(o, c)]
        )
        env.run(players)
        final_step = env.steps[-1]
        outcome = _classify_outcome(
            final_step[candidate_seat].reward,
            final_step[1 - candidate_seat].reward,
        )
        if outcome == "win":
            wins += 1
        elif outcome == "loss":
            losses += 1
        elif outcome == "tie":
            ties += 1
        else:
            errors += 1
    elapsed = time.perf_counter() - started
    return wins, losses, ties, errors, elapsed


def run_head_to_head(agent_a, agent_b, seeds, swap_seats=True):
    wins = losses = ties = errors = 0
    started = time.perf_counter()
    for idx, seed in enumerate(seeds):
        reset(agent_a)
        reset(agent_b)
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        a_seat = idx % 2 if swap_seats else 0
        players = (
            [lambda o, c=None: agent_a.agent(o, c), lambda o, c=None: agent_b.agent(o, c)]
            if a_seat == 0
            else [lambda o, c=None: agent_b.agent(o, c), lambda o, c=None: agent_a.agent(o, c)]
        )
        env.run(players)
        final_step = env.steps[-1]
        outcome = _classify_outcome(final_step[a_seat].reward, final_step[1 - a_seat].reward)
        if outcome == "win":
            wins += 1
        elif outcome == "loss":
            losses += 1
        elif outcome == "tie":
            ties += 1
        else:
            errors += 1
    elapsed = time.perf_counter() - started
    return wins, losses, ties, errors, elapsed


def print_result(label, result):
    wins, losses, ties, errors, elapsed = result
    games = wins + losses + ties + errors
    rate = 100.0 * wins / max(1, games)
    print(f"{label}: {wins}W/{losses}L/{ties}T/{errors}E = {rate:.1f}% in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="main.py")
    parser.add_argument("--baseline")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--no-swap", action="store_true", help="Disable seat swapping.")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.games))
    agent = load_module("candidate_agent", args.agent)
    swap = not args.no_swap

    print(f"Evaluating {args.agent} on seeds {seeds[0]}..{seeds[-1]} (swap_seats={swap})")
    print_result("candidate vs starter", run_vs_builtin(agent, "starter", seeds, swap_seats=swap))
    print_result("candidate vs random", run_vs_builtin(agent, "random", seeds[: min(10, len(seeds))], swap_seats=swap))

    if args.baseline:
        baseline = load_module("baseline_agent", args.baseline)
        print(f"\nBaseline: {args.baseline}")
        print_result("baseline vs starter", run_vs_builtin(baseline, "starter", seeds, swap_seats=swap))
        print_result("candidate vs baseline", run_head_to_head(agent, baseline, seeds, swap_seats=swap))


if __name__ == "__main__":
    main()
