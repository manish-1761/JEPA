#!/usr/bin/env python3
"""Generate final figures from the consolidated three-seed summary."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SUMMARY = ROOT / "Final_Report/consolidation/results/three_seed_summary.csv"
OUTPUT = ROOT / "Final_Report/figures"
METHODS = [
    ("supervised", "Supervised", "#4C78A8"),
    ("jepa", "JEPA", "#F58518"),
    ("mlm", "MLM", "#54A24B"),
]
FRACTIONS = [0.1, 0.25, 0.5, 1.0]
SEEDS = ["seed_42", "seed_123", "seed_2026"]


def load_summary():
    with SUMMARY.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = {}
    for row in rows:
        key = (row["method"], float(row["label_fraction"]), row["metric"])
        values[key] = row
    return values


def metric_arrays(values, method, metric):
    rows = [values[(method, fraction, metric)] for fraction in FRACTIONS]
    means = np.array([float(row["mean"]) for row in rows]) * 100
    deviations = np.array([float(row["sample_sd"]) for row in rows]) * 100
    return means, deviations


def save_figure(fig, stem):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_overall(values, metric, ylabel, title, stem):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    x = np.arange(len(FRACTIONS))
    for method, label, color in METHODS:
        mean, sd = metric_arrays(values, method, metric)
        ax.errorbar(x, mean, yerr=sd, marker="o", linewidth=2, capsize=3,
                    color=color, label=label)
    ax.set_xticks(x, ["10%", "25%", "50%", "100%"])
    ax.set_xlabel("Labeled training data")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, stem)


def plot_tasks(values):
    tasks = [
        ("choice_macro_f1", "CHOICE"),
        ("noul_macro_f1", "NOUL"),
        ("score_macro_f1", "SCORE"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    x = np.arange(len(FRACTIONS))
    for ax, (metric, task) in zip(axes, tasks):
        for method, label, color in METHODS:
            mean, sd = metric_arrays(values, method, metric)
            ax.errorbar(x, mean, yerr=sd, marker="o", linewidth=1.8,
                        capsize=2, color=color, label=label)
        ax.set_title(task)
        ax.set_xticks(x, ["10%", "25%", "50%", "100%"])
        ax.set_xlabel("Labeled data")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[-1].legend(frameon=False, loc="best")
    fig.suptitle("Task-wise Macro-F1 across label fractions")
    fig.tight_layout()
    save_figure(fig, "figure_3_taskwise_macro_f1")


def paired_differences(values, metric, baseline):
    means = []
    deviations = []
    for fraction in FRACTIONS:
        jepa = values[("jepa", fraction, metric)]
        other = values[(baseline, fraction, metric)]
        deltas = np.array(
            [float(jepa[seed]) - float(other[seed]) for seed in SEEDS]
        ) * 100
        means.append(float(deltas.mean()))
        deviations.append(float(deltas.std(ddof=1)))
    return np.array(means), np.array(deviations)


def plot_jepa_deltas(values):
    metrics = [
        ("overall_accuracy", "Accuracy difference (pp)"),
        ("overall_macro_f1", "Macro-F1 difference (pp)"),
    ]
    baselines = [
        ("supervised", "JEPA - Supervised", "#4C78A8"),
        ("mlm", "JEPA - MLM", "#54A24B"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharex=True)
    x = np.arange(len(FRACTIONS))
    offsets = [-0.08, 0.08]
    for ax, (metric, ylabel) in zip(axes, metrics):
        for offset, (baseline, label, color) in zip(offsets, baselines):
            mean, sd = paired_differences(values, metric, baseline)
            ax.errorbar(x + offset, mean, yerr=sd, marker="o", linewidth=1.8,
                        capsize=3, color=color, label=label)
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.7)
        ax.set_xticks(x, ["10%", "25%", "50%", "100%"])
        ax.set_xlabel("Labeled training data")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Seed-paired JEPA differences (mean ± sample SD; n=3)")
    fig.tight_layout()
    save_figure(fig, "figure_4_jepa_paired_comparisons")


def main():
    values = load_summary()
    plot_overall(
        values,
        "overall_accuracy",
        "Accuracy (%)",
        "Overall accuracy across label fractions",
        "figure_1_overall_accuracy",
    )
    plot_overall(
        values,
        "overall_macro_f1",
        "Macro-F1 (%)",
        "Overall Macro-F1 across label fractions",
        "figure_2_overall_macro_f1",
    )
    plot_tasks(values)
    plot_jepa_deltas(values)
    print(f"Wrote eight figure files (PNG and PDF) to {OUTPUT}")


if __name__ == "__main__":
    main()
