"""Plot JEPA loss and representation diagnostics from epoch metrics."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
METRICS_PATH = EXPERIMENT_DIR / "metrics" / "training_metrics.csv"
PLOTS_DIR = EXPERIMENT_DIR / "plots"


def main() -> None:
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(METRICS_PATH)
    with METRICS_PATH.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No epoch metrics to plot.")
    epochs = [int(row["epoch"]) for row in rows]
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    figures = [
        ("loss_vs_epoch.png", [
            ("train_loss", "Train loss"),
            ("val_loss", "Validation loss"),
        ], "JEPA normalized-MSE loss"),
        ("latent_std_vs_epoch.png", [
            ("mean_standard_deviation_across_dimensions", "Mean latent dimension SD"),
        ], "Validation representation standard deviation"),
        ("pairwise_similarity_vs_epoch.png", [
            ("mean_pairwise_cosine_similarity", "Mean pairwise cosine similarity"),
        ], "Validation representation similarity"),
        ("effective_rank_vs_epoch.png", [
            ("effective_rank", "Entropy effective rank"),
        ], "Validation representation effective rank"),
        ("representation_variance_vs_epoch.png", [
            ("mean_representation_variance", "Mean latent dimension variance"),
        ], "Validation representation variance"),
    ]
    for filename, series, title in figures:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for key, label in series:
            ax.plot(epochs, [float(row[key]) for row in rows], marker="o", label=label)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / filename, dpi=180)
        plt.close(fig)
    print(f"Generated {len(figures)} plots in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
