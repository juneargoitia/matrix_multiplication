from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd


def plot_runtime_vs_size(df: pd.DataFrame, output_dir: Path) -> Path:
    required = {"n", "block_size", "mean_s"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing required columns: {required - set(df.columns)}")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for block_size, grp in df.groupby("block_size", sort=True):
        grp_sorted = grp.sort_values("n")
        ax.plot(
            grp_sorted["n"],
            grp_sorted["mean_s"],
            marker="o",
            label=f"block_size = {block_size}",
        )

    ax.set_title("Block Matrix Multiplication Runtime vs. Matrix Size")
    ax.set_xlabel("Matrix dimension n (n x n)")
    ax.set_ylabel("Mean execution time (s)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    out_path = output_dir / "runtime_vs_size.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_block_size_sensitivity(df: pd.DataFrame, output_dir: Path) -> Path:
    required = {"n", "block_size", "mean_s"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing required columns: {required - set(df.columns)}")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for n_val, grp in df.groupby("n", sort=True):
        grp_sorted = grp.sort_values("block_size")
        ax.plot(
            grp_sorted["block_size"],
            grp_sorted["mean_s"],
            marker="s",
            label=f"n = {n_val}",
        )

    ax.set_xscale("log", base=2)
    ax.set_title("Sensitivity to Block Size")
    ax.set_xlabel("Block size b (b x b, log2 scale)")
    ax.set_ylabel("Mean execution time (s)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    out_path = output_dir / "block_size_sensitivity.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot benchmark summary results.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/tables/benchmark_summary.csv"),
        help="Path to summary CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/figures"),
        help="Directory to save generated PNG figures.",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)

    p1 = plot_runtime_vs_size(df, args.output_dir)
    p2 = plot_block_size_sensitivity(df, args.output_dir)
    print(f"Saved figures: {p1}, {p2}")


if __name__ == "__main__":
    main()