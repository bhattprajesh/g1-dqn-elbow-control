"""
make_plots.py

Generates all required plots (Section 9.2) from the CSVs produced by
train_dqn.py and evaluate_dqn.py:

  - Raw and moving-average training reward
  - Training success rate (rolling window)
  - Epsilon over episodes
  - Loss over episodes
  - Config A vs B comparison
  - Evaluation success rate by target angle

Usage:
    python make_plots.py --out_root .
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def moving_average(x, window=20):
    return pd.Series(x).rolling(window, min_periods=1).mean().values


def plot_config(results_dir, tag, out_dir):
    df = pd.read_csv(os.path.join(results_dir, "train_metrics.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Reward
    axes[0, 0].plot(df["episode"], df["reward"], alpha=0.3, label="raw")
    axes[0, 0].plot(df["episode"], moving_average(df["reward"]), label="moving avg (20)")
    axes[0, 0].set_title(f"{tag}: Training Reward")
    axes[0, 0].set_xlabel("Episode"); axes[0, 0].set_ylabel("Reward"); axes[0, 0].legend()

    # Success rate (rolling)
    rolling_success = pd.Series(df["success"]).rolling(20, min_periods=1).mean()
    axes[0, 1].plot(df["episode"], rolling_success)
    axes[0, 1].set_title(f"{tag}: Rolling Training Success Rate (window=20)")
    axes[0, 1].set_xlabel("Episode"); axes[0, 1].set_ylabel("Success rate")

    # Epsilon
    axes[1, 0].plot(df["episode"], df["epsilon"])
    axes[1, 0].set_title(f"{tag}: Epsilon Decay")
    axes[1, 0].set_xlabel("Episode"); axes[1, 0].set_ylabel("Epsilon")

    # Loss
    axes[1, 1].plot(df["episode"], df["avg_loss"])
    axes[1, 1].set_title(f"{tag}: Avg Loss per Episode")
    axes[1, 1].set_xlabel("Episode"); axes[1, 1].set_ylabel("Huber loss")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{tag}_training_plots.png"), dpi=150)
    plt.close(fig)
    return df


def plot_config_comparison(df_a, df_b, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df_a["episode"], moving_average(df_a["reward"]), label="Config A (decay=0.995)")
    ax.plot(df_b["episode"], moving_average(df_b["reward"]), label="Config B (decay=0.985)")
    ax.set_title("Config A vs Config B: Training Reward (moving avg)")
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "config_comparison.png"), dpi=150)
    plt.close(fig)


def plot_eval_by_goal(eval_csv_path, tag, out_dir):
    df = pd.read_csv(eval_csv_path)
    summary = df.groupby("goal")["success"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(summary["goal"].astype(str), summary["success"])
    ax.set_ylim(0, 1)
    ax.set_title(f"{tag}: Evaluation Success Rate by Target Angle")
    ax.set_xlabel("Goal angle (rad)"); ax.set_ylabel("Success rate")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{tag}_eval_by_goal.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_root", type=str, default=".")
    args = parser.parse_args()

    results_root = os.path.join(args.out_root, "results")
    plots_dir = os.path.join(results_root, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df_a = plot_config(os.path.join(results_root, "config_a"), "config_a", plots_dir)
    df_b = plot_config(os.path.join(results_root, "config_b"), "config_b", plots_dir)
    plot_config_comparison(df_a, df_b, plots_dir)

    for tag in ["config_a", "config_b"]:
        eval_path = os.path.join(results_root, tag, "eval_dqn.csv")
        if os.path.exists(eval_path):
            plot_eval_by_goal(eval_path, tag, plots_dir)

    print(f"All plots saved to {plots_dir}")


if __name__ == "__main__":
    main()
