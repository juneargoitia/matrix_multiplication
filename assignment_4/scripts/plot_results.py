from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def asymmetric_iqr_yerr(
    df: pd.DataFrame,
    median_col: str,
    q25_col: str,
    q75_col: str,
    iqr_col: Optional[str] = None,
) -> Optional[np.ndarray]:
    med = pd.to_numeric(df[median_col], errors="coerce")
    if q25_col in df.columns and q75_col in df.columns:
        q25 = pd.to_numeric(df[q25_col], errors="coerce")
        q75 = pd.to_numeric(df[q75_col], errors="coerce")
        low = np.maximum(0.0, (med - q25).to_numpy(dtype=float))
        high = np.maximum(0.0, (q75 - med).to_numpy(dtype=float))
        if np.all(np.isnan(low)) and np.all(np.isnan(high)):
            return None
        return np.vstack([np.nan_to_num(low, nan=0.0), np.nan_to_num(high, nan=0.0)])

    if iqr_col and iqr_col in df.columns:
        iqr = pd.to_numeric(df[iqr_col], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isnan(iqr)):
            return None
        half = np.maximum(0.0, np.nan_to_num(iqr, nan=0.0) / 2.0)
        return np.vstack([half, half])

    return None

def plot_time_vs_workers(df: pd.DataFrame, output_dir: Path) -> Path:
    spark_df = df[df["method"] == "spark_block_int64"].copy()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    for (n_val, b_val), grp in spark_df.groupby(["n", "block_size"], sort=True):
        g = grp.sort_values("workers")
        y = pd.to_numeric(g["action_median_s"], errors="coerce")
        yerr = asymmetric_iqr_yerr(g, "action_median_s", "action_q25_s", "action_q75_s", "action_iqr_s")
        ax.errorbar(
            g["workers"],
            y,
            yerr=yerr,
            marker="o",
            capsize=4,
            label=f"Spark n={n_val}, b={b_val}",
        )

    ax.set_title("Strong Scaling: Execution Time vs. Workers (median & IQR)")
    ax.set_xlabel("Worker slots k (local[k])")
    ax.set_ylabel("Spark action time (s)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out = output_dir / "time_vs_workers.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_speedup_vs_workers(df: pd.DataFrame, output_dir: Path) -> Path:
    spark_df = df[df["method"] == "spark_block_int64"].copy()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    all_workers = sorted(spark_df["workers"].dropna().unique())
    if all_workers:
        ax.plot(all_workers, all_workers, linestyle="--", color="gray", label="Ideal linear speedup (S=k)")

    for (n_val, b_val), grp in spark_df.groupby(["n", "block_size"], sort=True):
        g = grp.sort_values("workers")
        ax.plot(
            g["workers"],
            pd.to_numeric(g["speedup_vs_w1"], errors="coerce"),
            marker="o",
            label=f"n={n_val}, b={b_val}",
        )

    ax.set_title("Speedup vs. Workers (relative to workers = 1)")
    ax.set_xlabel("Worker slots k (local[k])")
    ax.set_ylabel("Speedup S_k = T_1 / T_k")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out = output_dir / "speedup_vs_workers.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_efficiency_vs_workers(df: pd.DataFrame, output_dir: Path) -> Path:
    spark_df = df[df["method"] == "spark_block_int64"].copy()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    for (n_val, b_val), grp in spark_df.groupby(["n", "block_size"], sort=True):
        g = grp.sort_values("workers")
        ax.plot(
            g["workers"],
            pd.to_numeric(g["efficiency_vs_w1"], errors="coerce"),
            marker="s",
            label=f"n={n_val}, b={b_val}",
        )

    ax.axhline(1.0, linestyle="--", color="gray", label="Ideal efficiency (1.0)")
    ax.set_title("Parallel Efficiency vs. Workers (relative to workers = 1)")
    ax.set_xlabel("Worker slots k (local[k])")
    ax.set_ylabel("Efficiency E_k = S_k / k")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out = output_dir / "efficiency_vs_workers.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_baseline_comparison(df: pd.DataFrame, output_dir: Path) -> Path:
    sizes = sorted(df["n"].dropna().unique())
    n_cols = max(1, len(sizes))
    fig, axes = plt.subplots(nrows=1, ncols=n_cols, figsize=(5.5 * n_cols, 4.5), squeeze=False)

    for idx, n_val in enumerate(sizes):
        ax = axes[0][idx]
        sub = df[df["n"] == n_val].copy()
        labels: List[str] = []
        medians: List[float] = []
        lows: List[float] = []
        highs: List[float] = []

        for _, row in sub.sort_values(["method", "block_size", "workers"]).iterrows():
            med = pd.to_numeric(row.get("action_median_s"), errors="coerce")
            if pd.isna(med):
                continue
            q25 = pd.to_numeric(row.get("action_q25_s"), errors="coerce")
            q75 = pd.to_numeric(row.get("action_q75_s"), errors="coerce")
            m_name = str(row["method"])
            if m_name == "numpy_int64_seq":
                lbl = "NumPy int64"
            elif m_name == "local_block_int64":
                lbl = f"Local b={int(row['block_size'])}"
            else:
                lbl = f"Spark b={int(row['block_size'])} w={int(row['workers'])}"

            labels.append(lbl)
            medians.append(float(med))
            lows.append(float(max(0.0, med - q25)) if pd.notna(q25) else 0.0)
            highs.append(float(max(0.0, q75 - med)) if pd.notna(q75) else 0.0)

        x_pos = np.arange(len(labels))
        ax.bar(x_pos, medians, yerr=[lows, highs], capsize=3)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_yscale("log")
        ax.set_title(f"Baseline Comparison (n = {int(n_val)})")
        ax.set_ylabel("Time (s, log scale, IQR error)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    out = output_dir / "baseline_comparison.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_memory_rss(df: pd.DataFrame, output_dir: Path) -> Path:
    spark_df = df[df["method"] == "spark_block_int64"].copy()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    for (n_val, b_val), grp in spark_df.groupby(["n", "block_size"], sort=True):
        g = grp.sort_values("workers")
        y = pd.to_numeric(g["rss_median_mb"], errors="coerce")
        yerr = asymmetric_iqr_yerr(g, "rss_median_mb", "rss_q25_mb", "rss_q75_mb", "rss_iqr_mb")
        ax.errorbar(
            g["workers"],
            y,
            yerr=yerr,
            marker="d",
            capsize=4,
            label=f"n={n_val}, b={b_val}",
        )

    ax.set_title("Process-Tree Peak RSS vs. Workers (median & IQR)")
    ax.set_xlabel("Worker slots k (local[k])")
    ax.set_ylabel("Peak RSS (MB)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out = output_dir / "memory_rss_vs_workers.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark plots from summary CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/tables/benchmark_summary.csv"),
        help="Path to summary CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/figures"),
        help="Directory to save PNG figures.",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)

    generated = [
        plot_time_vs_workers(df, args.output_dir),
        plot_speedup_vs_workers(df, args.output_dir),
        plot_efficiency_vs_workers(df, args.output_dir),
        plot_baseline_comparison(df, args.output_dir),
        plot_memory_rss(df, args.output_dir),
    ]
    print("Generated figures:", ", ".join(str(p) for p in generated))


if __name__ == "__main__":
    main()