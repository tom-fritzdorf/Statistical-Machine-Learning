from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


directory = Path(__file__).resolve().parent / "data"
plot_dir = Path(__file__).resolve().parent / "figures"
plot_dir.mkdir(parents=True, exist_ok=True)

omega_values = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]

cmap = plt.get_cmap("tab20")

colors = {
    omega: cmap(i)
    for i, omega in enumerate(omega_values)
}

for decks in ["1", "2", "6", "8", "inf"]:
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5), sharex=True, sharey=True
    )

    for ax, state_space in zip(axes, ["S1", "S2"]):
        plotted = False

        for omega in omega_values:
            prefix = f"Q_{state_space}_decks{decks}_omega{omega}"

            # Supports filenames containing a training seed.
            files = sorted(directory.glob(f"{prefix}_seed*.csv"))

            # Also supports your original filenames without a seed.
            if not files:
                original_file = directory / f"{prefix}.csv"
                if original_file.exists():
                    files = [original_file]

            if not files:
                print(f"No training files found for {prefix}")
                continue

            # Each column contains one training run.
            runs = pd.concat(
                [
                    pd.read_csv(file).set_index("episode")["avg_reward"]
                    for file in files
                ],
                axis=1,
            ).sort_index()

            # Compare runs only at episodes present in every file.
            runs = runs.dropna()

            if runs.empty:
                print(f"No common episode checkpoints for {prefix}")
                continue

            episodes = runs.index.to_numpy()
            mean_reward = runs.mean(axis=1).to_numpy()

            ax.plot(
                episodes,
                mean_reward,
                color=colors[omega],
                label=rf"$\omega={omega}$",
            )

            # With multiple seeds, show variability across runs.
            if len(files) > 1:
                std_reward = runs.std(axis=1, ddof=1).to_numpy()

                ax.fill_between(
                    episodes,
                    mean_reward - std_reward,
                    mean_reward + std_reward,
                    color=colors[omega],
                    alpha=0.15,
                )

            plotted = True

        ax.set_title(f"Q-learning on {state_space}")
        ax.set_xlabel("Training episodes")
        ax.grid(alpha=0.3)

        if plotted:
            ax.legend()
        else:
            ax.text(
                0.5, 0.5, "No data found",
                transform=ax.transAxes,
                ha="center",
            )

    axes[0].set_ylabel("Cumulative average training reward")

    deck_label = "∞" if decks == "inf" else decks
    fig.suptitle(f"Learning-rate comparison — decks: {deck_label}")
    fig.tight_layout()

    output_file = plot_dir / f"learning_rates_decks{decks}.png"
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {output_file}")