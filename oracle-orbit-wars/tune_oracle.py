"""Small fixed-seed random tuner for ORACLE heuristic parameters.

This is intentionally simple and deterministic. It tests candidate parameter
sets against the built-in starter and keeps only changes that improve the
fixed-seed score.
"""
import argparse
import random
import time

from kaggle_environments import make

import main

SEARCH_SPACE = {
    "defense_horizon": [6, 8, 10, 12],
    "defense_margin": [3, 5, 7],
    "defense_wait_slack": [1, 2, 3],
    "expand_avail_min": [6, 8, 10, 12],
}


def reset():
    if hasattr(main, "reset_state"):
        main.reset_state()


def score_params(params, seeds):
    score = 0
    wins = losses = ties = 0
    for idx, seed in enumerate(seeds):
        reset()
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        seat = idx % 2
        players = (
            [lambda o, c=None: main.agent(o, params), "starter"]
            if seat == 0
            else ["starter", lambda o, c=None: main.agent(o, params)]
        )
        env.run(players)
        reward = env.steps[-1][seat].reward
        if reward == 1:
            wins += 1
            score += 1
        elif reward == -1 or reward is None:
            losses += 1
            score -= 1
        else:
            ties += 1
    return score, wins, losses, ties


def mutate(params, rng):
    candidate = dict(params)
    key = rng.choice(list(SEARCH_SPACE))
    choices = [v for v in SEARCH_SPACE[key] if v != candidate.get(key)]
    if choices:
        candidate[key] = rng.choice(choices)
    return candidate


def main_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=7)
    args = parser.parse_args()

    rng = random.Random(args.random_seed)
    seeds = list(range(args.seed_start, args.seed_start + args.games))
    best = {k: main.DEFAULT_PARAMS[k] for k in SEARCH_SPACE}
    best["use_mcts"] = False

    best_score, wins, losses, ties = score_params(best, seeds)
    print(f"baseline {best}: score={best_score}, {wins}W/{losses}L/{ties}T", flush=True)

    started = time.perf_counter()
    for i in range(args.iterations):
        candidate = mutate(best, rng)
        score, wins, losses, ties = score_params(candidate, seeds)
        print(f"iter {i:02d} {candidate}: score={score}, {wins}W/{losses}L/{ties}T", flush=True)
        if score > best_score:
            best = candidate
            best_score = score
            print("  accepted", flush=True)

    elapsed = time.perf_counter() - started
    print(f"best {best}: score={best_score}, elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main_cli()
