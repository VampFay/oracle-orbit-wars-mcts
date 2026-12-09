"""Test script for ORACLE agent — runs 20 games vs starter."""
import logging
import random

import main

logging.getLogger("kaggle_environments.envs.open_spiel_env.open_spiel_env").setLevel(logging.ERROR)


def main_test():
    from kaggle_environments import make

    print("=== ORACLE Agent Test ===\n")

    # vs starter
    wins, losses = 0, 0
    for _ in range(20):
        main.reset_state()
        seed = random.randint(0, 999999)
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run([lambda o, c=None: main.agent(o, c), "starter"])
        reward = env.steps[-1][0].reward
        if reward == 1:
            wins += 1
        elif reward == -1:
            losses += 1
    print(f"vs starter (20 games): {wins}W / {losses}L = {100 * wins / 20:.0f}%")

    # vs random
    wins, losses = 0, 0
    for _ in range(10):
        main.reset_state()
        seed = random.randint(0, 999999)
        env = make("orbit_wars", configuration={"seed": seed}, debug=False)
        env.run([lambda o, c=None: main.agent(o, c), "random"])
        reward = env.steps[-1][0].reward
        if reward == 1:
            wins += 1
        elif reward == -1:
            losses += 1
    print(f"vs random (10 games):  {wins}W / {losses}L = {100 * wins / 10:.0f}%")

    print("\n=== Done ===")


if __name__ == "__main__":
    main_test()
