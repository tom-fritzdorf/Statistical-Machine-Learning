# For intro to AI gym, see https://www.oreilly.com/learning/introduction-to-reinforcement-learning-and-openai-gym

# For blackjack and reinforcement learning, see Example 5.1 p. 76 in Sutton & Barto
# In that example, an infinite deck is used

import blackjack_extended as bjk #The extended Black-Jack environment
import blackjack_base as bjk_base #The standard sum-based Black-Jack environment
from math import inf
import RL as rl
import sys
import os
import random
import numpy as np
import plotting as pl
import time
import matplotlib
import pandas as pd
from pathlib import Path
import csv


matplotlib.style.use('ggplot')
def evaluate_policy(Q, env, n_episodes=50_000):
    rewards = np.empty(n_episodes)
    unseen_states = 0
    decisions = 0

    for episode in range(n_episodes):
        state = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            decisions += 1
            action_values = Q.get(state)

            if action_values is None:
                # The policy has not learned this state.
                action = env.action_space.sample()
                unseen_states += 1
            else:
                action = int(np.argmax(action_values))

            state, reward, done, _ = env.step(action)
            total_reward += reward

        rewards[episode] = total_reward

    return {
        "mean_reward": float(rewards.mean()),
        "standard_error": float(
            rewards.std(ddof=1) / np.sqrt(n_episodes)
        ),
        "unseen_fraction": unseen_states / decisions,
    }


if __name__ == "__main__":
    directory = os.path.join(sys.path[0], "data")
    os.makedirs(directory, exist_ok=True)

    n_sims = 100000
    n_eval = 50000

    seed = 31233

    best_omega = {
        "S1": {1: 0.8, 2: 0.9, 6: 0.5, 8: 0.7, inf: 0.7},
        "S2": {1: 0.9, 2: 0.9, 6: 0.4, 8: 0.7, inf: 0.6},
    }

    exploration_schedules = {
        "constant": 0.05,
        "slow_decay": lambda episode: (
            0.05 / ((episode) / 10_000) ** 0.5
        ),
        "fast_decay": lambda episode: (
            0.05 / ((episode) / 1_000) ** 0.5
        ),
    }

    cases = [
        ("S1", bjk.BlackjackEnvExtend),
        ("S2", bjk_base.BlackjackEnvBase),
    ]

    results_path = os.path.join(
        directory, "exploration_results.csv"
    )

    write_header = (
        not os.path.exists(results_path)
        or os.path.getsize(results_path) == 0
    )

    with open(results_path, "a", newline="") as file:
        writer = csv.writer(file)

        if write_header:
            writer.writerow([
                "decks", "state_space", "omega",
                "exploration", "seed",
                "training_episodes", "evaluation_episodes",
                "training_reward", "mean_reward",
                "standard_error", "unseen_fraction",
                "training_seconds",
            ])

        for decks in [1, 2, 6, 8, inf]:
            for state_space, Env in cases:
                omega = best_omega[state_space][decks]

                for schedule_name, epsilon in (
                    exploration_schedules.items()
                ):

                    random.seed(seed)

                    env = Env(decks=decks, seed=seed)
                    env.action_space.seed(seed)

                    filename = (
                        f"epsilon_{state_space}_decks{decks}"
                        f"_omega{omega}_{schedule_name}"
                        f"_seed{seed}.csv"
                    )

                    start = time.perf_counter()

                    learned_Q, training_reward, counts = (
                        rl.learn_Q(
                            env,
                            n_sims,
                            gamma=1,
                            omega=omega,
                            epsilon=epsilon,
                            episode_file=os.path.join(
                                directory, filename
                            ),
                        )
                    )

                    training_time = (
                        time.perf_counter() - start
                    )

                    # Separate from training and the earlier
                    # learning-rate evaluation seeds.
                    test_env = Env(
                        decks=decks,
                        seed=seed + 200_000,
                    )
                    test_env.action_space.seed(
                        seed + 200_001
                    )

                    result = evaluate_policy(
                        learned_Q,
                        test_env,
                        n_episodes=n_eval,
                    )

                    writer.writerow([
                        decks, state_space, omega,
                        schedule_name, seed,
                        n_sims, n_eval,
                        training_reward,
                        result["mean_reward"],
                        result["standard_error"],
                        result["unseen_fraction"],
                        training_time,
                    ])
                    file.flush()

                    print(
                        f"Decks={decks}, {state_space}, "
                        f"omega={omega}, {schedule_name}, "
                        f"seed={seed}: "
                        f"reward={result['mean_reward']:.4f}"
                    )