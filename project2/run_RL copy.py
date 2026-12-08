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
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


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
    directory = "{}/data".format(sys.path[0])
    if not os.path.exists(directory):
        os.makedirs(directory)
    path_fun = lambda x: "{}/{}_{}.txt".format(directory,x, decks)
    # init constants
    omega = 0.77        # power decay of the learning rate
    n_sims = 6*10 ** 4    # Number of episodes generated
    epsilon = 0.05      # Probability in epsilon-soft strategy
    init_val = 0.0
    warmup = n_sims//10
    # Directory to save plots in
    plot_dir = "{}/figures/".format(sys.path[0])
    seed = 31233

    cases = [
    ("S1", bjk.BlackjackEnvExtend),
    ("S2", bjk_base.BlackjackEnvBase),
    ]   
    omgea_lst = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    # Best model for part (d)
    best_reward = -np.inf
    best_omega = None
    best_Q = None

    for decks in [1, 2, 6, 8, inf]:
        for state_space, Env in cases:
            for omega in omgea_lst:
                random.seed(seed)

                env = Env(decks=decks, seed=seed)
                env.action_space.seed(seed)

                filename = (
                    f"Q_{state_space}_decks{decks}"
                    f"_omega{omega}.csv"
                )

                start = time.perf_counter()

                learned_Q, training_reward, counts = rl.learn_Q(
                    env,
                    n_sims,
                    gamma=1,
                    omega=omega,
                    epsilon=0.05,
                    episode_file=os.path.join(directory, filename),
                )

                training_time = time.perf_counter() - start

                # Fixed evaluation seed, separate from training.
                test_env = Env(decks=decks, seed=seed + 100_000)
                test_env.action_space.seed(seed + 100_001)

                result = evaluate_policy(
                    learned_Q, test_env, n_episodes=50_000
                )

                print(
                    f"Decks: {decks}, {state_space}, omega: {omega} | "
                    f"Reward: {result['mean_reward']:.4f} "
                    f"± {1.96 * result['standard_error']:.4f} | "
                    f"Training time: {training_time:.2f}s"
                )
                                # Save best Q-learning policy for S2, 6 decks
                if decks == 6 and state_space == "S2":
                    if result["mean_reward"] > best_reward:
                        best_reward = result["mean_reward"]
                        best_omega = omega
                        best_Q = {
                            state: q.copy()
                            for state, q in learned_Q.items()
                        }

    # Part (d): Plot the best learned blackjack strategy

    print(f"\nBest omega: {best_omega}")
    print(f"Best evaluation reward: {best_reward:.4f}")


    # Print the same strategy used in the plots
    for usable_ace in [False, True]:
        print(f"\nUsable ace: {usable_ace}")
        print("Player | A  2  3  4  5  6  7  8  9 10")

        for player_sum in range(12, 22):
            actions = []

            for dealer_card in range(1, 11):
                state = (player_sum, dealer_card, usable_ace)

                if state in best_Q:
                    action = np.argmax(best_Q[state])
                    actions.append("H" if action == 1 else "S")
                else:
                    actions.append("?")

            print(f"{player_sum:>6} | " + "  ".join(actions))


    os.makedirs(plot_dir, exist_ok=True)

    for usable_ace in [False, True]:

        # 0 = Stay, 1 = Hit
        strategy = np.full((10, 10), np.nan)

        for i, player_sum in enumerate(range(12, 22)):
            for j, dealer_card in enumerate(range(1, 11)):
                state = (player_sum, dealer_card, usable_ace)

                if state in best_Q:
                    strategy[i, j] = np.argmax(best_Q[state])

        fig, ax = plt.subplots(figsize=(11, 7))

        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(["lightcoral", "lightgreen"])
        cmap.set_bad("lightgray")

        ax.imshow(strategy, cmap=cmap, vmin=0, vmax=1)

        ax.set_xticks(range(10))
        ax.set_xticklabels(["A", "2", "3", "4", "5",
                            "6", "7", "8", "9", "10"])

        ax.set_yticks(range(10))
        ax.set_yticklabels(range(12, 22))

        ax.set_xlabel("Dealer showing")
        ax.set_ylabel("Player sum")

        title = "With usable ace" if usable_ace else "Without usable ace"
        ax.set_title(f"Learned strategy - {title}\n"
                    f"6 decks, omega = {best_omega}")

        # Write H/S in each cell
        for i in range(10):
            for j in range(10):
                if np.isnan(strategy[i, j]):
                    label = "?"
                else:
                    label = "H" if strategy[i, j] == 1 else "S"

                ax.text(j, i, label, ha="center",
                        va="center", fontsize=11)

        fig.tight_layout()

        filename = "strategy_ace.png" if usable_ace else "strategy_no_ace.png"
        fig.savefig(os.path.join(plot_dir, filename), dpi=300)
        plt.close(fig)
