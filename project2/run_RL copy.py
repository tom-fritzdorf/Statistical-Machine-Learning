import blackjack_extended as bjk
import blackjack_base as bjk_base
from math import inf
import RL as rl
import sys
import os
import plotting as pl
import time
import matplotlib
import matplotlib.pyplot as plt

matplotlib.style.use("ggplot")

if __name__ == "__main__":

    test = 1  # 1 = MC, 2 = Expanded Q-learning, 3 = Sum Q-learning

    directory = "{}/data".format(sys.path[0])
    plot_dir = "{}/figures/".format(sys.path[0])

    os.makedirs(directory, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    path_fun = lambda x: "{}/{}_{}.txt".format(directory, x, decks)

    # Initialize constants
    omega = 0.77
    n_sims = 10**5
    epsilon = 0.05
    init_val = 0.0
    warmup = n_sims // 10

    for decks in [1, 2, 6, 8, inf]:

        print("----- deck number equal to {} -----".format(decks))

        seed = 31233

        env = bjk.BlackjackEnvExtend(decks=decks, seed=seed)
        sum_env = bjk_base.BlackjackEnvBase(decks=decks, seed=seed)

        # MONTE CARLO
        if test == 1:

            print("----- Starting MC training on expanded state space -----")

            start_time_MC = time.time()

            Q_MC, MC_avg_reward, state_action_count = rl.learn_MC(
                env, n_sims, gamma=1, epsilon=epsilon,
                init_val=init_val,
                episode_file=path_fun("hand_MC_state"),
                warmup=warmup
            )

            print("Number of explored states:", len(Q_MC))
            print("Cumulative avg. reward:", MC_avg_reward)

            time_to_completion_MC = time.time() - start_time_MC

            # Plot MC value function
            Q_conv_MC = rl.convert_to_sum_states(Q_MC, env)
            V_conv_MC = rl.convert_to_value_function(Q_conv_MC)
            V_conv_filt_MC = rl.fill_missing_sum_states(
                rl.filter_states(V_conv_MC)
            )

            pl.plot_value_function(
                V_conv_filt_MC,
                title="Expanded state MC, " + str(decks) + " decks",
                directory=plot_dir,
                file_name="3D_exp_MC_" + str(decks) + "_decks.png"
            )

            env_types = ["hand_MC"]

        # EXPANDED STATE Q-LEARNING
        elif test == 2:

            print("----- Starting Q-learning on expanded state space -----")

            start_time_expanded = time.time()

            Q, avg_reward, state_action_count = rl.learn_Q(
                env, n_sims, gamma=1, omega=omega,
                epsilon=epsilon, init_val=init_val,
                episode_file=path_fun("hand_state"),
                warmup=warmup
            )

            print("Number of explored states:", len(Q))
            print("Cumulative avg. reward:", avg_reward)

            time_to_completion_expanded = time.time() - start_time_expanded

            # Plot expanded Q-learning value function
            Q_conv = rl.convert_to_sum_states(Q, env)
            V_conv = rl.convert_to_value_function(Q_conv)
            V_conv_filt = rl.fill_missing_sum_states(
                rl.filter_states(V_conv)
            )

            pl.plot_value_function(
                V_conv_filt,
                title="Expanded state, " + str(decks) + " decks",
                directory=plot_dir,
                file_name="3D_exp_" + str(decks) + "_decks.png"
            )

            env_types = ["hand"]

        # SUM-BASED Q-LEARNING
        elif test == 3:

            print("----- Starting Q-learning for sum-based state space -----")

            start_time_sum = time.time()

            sumQ, sum_avg_reward, sum_state_action_count = rl.learn_Q(
                sum_env, n_sims, omega=omega,
                epsilon=epsilon, init_val=init_val,
                episode_file=path_fun("sum_state"),
                warmup=warmup
            )

            time_to_completion_sum = time.time() - start_time_sum

            print("Number of explored states:", len(sumQ))
            print("Cumulative avg. reward:", sum_avg_reward)

            # Plot sum-based Q-learning value function
            V_sum = rl.convert_to_value_function(sumQ)
            V_sum_filt = rl.fill_missing_sum_states(
                rl.filter_states(V_sum)
            )

            pl.plot_value_function(
                V_sum_filt,
                title="Sum state, " + str(decks) + " decks",
                directory=plot_dir,
                file_name="3D_sum_" + str(decks) + "_decks.png"
            )

            env_types = ["sum"]

        else:
            raise ValueError("test must be 1, 2 or 3")

        # Plot average reward for the selected algorithm
        fig, lgd = pl.plot_avg_reward_episode(
            directory, env_types, [str(decks)]
        )

        fig.savefig(
            "{}/avgReturnEp_test{}_ndeck{}.png".format(
                plot_dir, test, decks
            ),
            bbox_extra_artists=(lgd,),
            bbox_inches="tight"
        )

        plt.close(fig)