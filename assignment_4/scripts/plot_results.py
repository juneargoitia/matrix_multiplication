from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPARK = "spark_block_int64"
NUMPY = "numpy_int64_seq"
LOCAL = "local_block_int64"


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def iqr_yerr(g: pd.DataFrame, med: str, q25: str, q75: str) -> Optional[np.ndarray]:
    if q25 not in g.columns or q75 not in g.columns:
        return None
    m, lo, hi = _num(g, med), _num(g, q25), _num(g, q75)
    low = np.nan_to_num(np.maximum(0.0, (m - lo).to_numpy(float)), nan=0.0)
    high = np.nan_to_num(np.maximum(0.0, (hi - m).to_numpy(float)), nan=0.0)
    if not (low.any() or high.any()):
        return None
    return np.vstack([low, high])


def _panels(spark: pd.DataFrame, title: str, ylabel: str):
    """One axis per blocks_per_dim (shared y), returns fig, list of (nb, ax)."""
    nbs = sorted(spark["blocks_per_dim"].dropna().unique())
    nbs = nbs or [None]
    fig, axes = plt.subplots(1, len(nbs), figsize=(5.2 * len(nbs), 4.6), squeeze=False, sharey=True)
    fig.suptitle(title, fontsize=11)
    axes[0][0].set_ylabel(ylabel)
    return fig, list(zip(nbs, axes[0]))


def _sub(spark: pd.DataFrame, nb) -> pd.DataFrame:
    return spark if nb is None else spark[spark["blocks_per_dim"] == nb]


def _finish(fig, out: Path) -> Path:
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_time(df: pd.DataFrame, outdir: Path) -> Path:
    spark = df[df["method"] == SPARK]
    numpy_base = df[df["method"] == NUMPY].groupby("n")["action_median_s"].median()
    fig, panels = _panels(spark, "Strong scaling: Spark time vs worker slots (median, IQR bars)", "Spark action time (s, log)")
    for nb, ax in panels:
        sub = _sub(spark, nb)
        for i, (n, g) in enumerate(sub.groupby("n")):
            g = g.sort_values("workers")
            color = f"C{i}"
            ax.errorbar(g["workers"], _num(g, "action_median_s"), yerr=iqr_yerr(g, "action_median_s", "action_q25_s", "action_q75_s"),
                        marker="o", capsize=3, color=color, label=f"Spark n={n}")
            if n in numpy_base.index:
                ax.axhline(numpy_base[n], color=color, linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.set_xlabel("Worker slots k (local[k])")
        ax.set_xticks(sorted(sub["workers"].dropna().unique()))
        ax.set_title(f"{int(nb)}x{int(nb)} blocks" if nb is not None else "")
        ax.grid(True, linestyle="--", alpha=0.4)
    panels[0][1].plot([], [], color="gray", linestyle=":", label="NumPy int64 sequential (same colour = same n)")
    panels[0][1].legend(fontsize=7)
    return _finish(fig, outdir / "time_vs_workers.png")


def plot_speedup(df: pd.DataFrame, outdir: Path) -> Path:
    spark = df[df["method"] == SPARK]
    fig, panels = _panels(spark, "Strong scaling: speedup S = T(local[1]) / T(local[k])", "Speedup")
    for nb, ax in panels:
        sub = _sub(spark, nb)
        ks = sorted(sub["workers"].dropna().unique())
        ax.plot(ks, ks, linestyle="--", color="gray", label="ideal S = k")
        bound = sub.groupby("workers")["task_bound_speedup"].first()
        if bound.notna().any():
            ax.plot(bound.index, bound.values, marker="x", color="black", linestyle=":", linewidth=1,
                    label="bound from nb tasks: nb / ceil(nb/k)")
        for i, (n, g) in enumerate(sub.groupby("n")):
            g = g.sort_values("workers")
            ax.plot(g["workers"], _num(g, "speedup_vs_w1"), marker="o", color=f"C{i}", label=f"n={n}")
        ax.set_xlabel("Worker slots k")
        ax.set_xticks(ks)
        ax.set_title(f"{int(nb)}x{int(nb)} blocks" if nb is not None else "")
        ax.grid(True, linestyle="--", alpha=0.4)
    panels[0][1].legend(fontsize=7)
    return _finish(fig, outdir / "speedup_vs_workers.png")


def plot_efficiency(df: pd.DataFrame, outdir: Path) -> Path:
    spark = df[df["method"] == SPARK]
    fig, panels = _panels(spark, "Parallel efficiency E = S / k", "Efficiency")
    for nb, ax in panels:
        sub = _sub(spark, nb)
        for i, (n, g) in enumerate(sub.groupby("n")):
            g = g.sort_values("workers")
            ax.plot(g["workers"], _num(g, "efficiency_vs_w1"), marker="s", color=f"C{i}", label=f"n={n}")
        ax.axhline(1.0, linestyle="--", color="gray", label="ideal 1.0")
        ax.set_xlabel("Worker slots k")
        ax.set_xticks(sorted(sub["workers"].dropna().unique()))
        ax.set_title(f"{int(nb)}x{int(nb)} blocks" if nb is not None else "")
        ax.grid(True, linestyle="--", alpha=0.4)
    panels[0][1].legend(fontsize=7)
    return _finish(fig, outdir / "efficiency_vs_workers.png")


def plot_baselines(df: pd.DataFrame, outdir: Path) -> Path:
    sizes = sorted(df["n"].dropna().unique())
    fig, axes = plt.subplots(1, max(1, len(sizes)), figsize=(4.6 * max(1, len(sizes)), 4.4), squeeze=False)
    fig.suptitle("Spark vs sequential baselines (median, IQR bars; same inputs, int64)", fontsize=11)
    for ax, n in zip(axes[0], sizes):
        sub = df[df["n"] == n]
        labels: List[str] = []
        vals: List[float] = []
        errs: List[List[float]] = [[], []]
        colors: List[str] = []
        for _, r in sub.sort_values(["method", "block_size", "workers"]).iterrows():
            m = pd.to_numeric(r.get("action_median_s"), errors="coerce")
            if pd.isna(m):
                continue
            if r["method"] == NUMPY:
                lab, col = "NumPy\nint64", "tab:gray"
            elif r["method"] == LOCAL:
                lab, col = f"local block\nb={int(r['block_size'])}", "tab:green"
            else:
                lab, col = f"Spark b={int(r['block_size'])}\nk={int(r['workers'])}", "tab:blue"
            q25, q75 = pd.to_numeric(r.get("action_q25_s"), errors="coerce"), pd.to_numeric(r.get("action_q75_s"), errors="coerce")
            labels.append(lab); vals.append(m); colors.append(col)
            errs[0].append(0.0 if pd.isna(q25) else max(0.0, m - q25))
            errs[1].append(0.0 if pd.isna(q75) else max(0.0, q75 - m))
        x = np.arange(len(vals))
        ax.bar(x, vals, yerr=errs, color=colors, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yscale("log")
        ax.set_title(f"n={int(n)}")
        ax.set_ylabel("time (s, log)")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    return _finish(fig, outdir / "baseline_comparison.png")


def plot_shuffle(df: pd.DataFrame, outdir: Path) -> Optional[Path]:
    spark = df[(df["method"] == SPARK) & (_num(df, "shuffle_write_mb_median") > 0)]
    if spark.empty:
        return None
    one = spark.groupby(["n", "block_size"], as_index=False).agg(
        measured=("shuffle_write_mb_median", "median"), estimated=("est_shuffle_mb", "first"))
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    ax.scatter(one["estimated"], one["measured"], color="tab:blue")
    for _, r in one.iterrows():
        ax.annotate(f"n={int(r['n'])}\nb={int(r['block_size'])}", (r["estimated"], r["measured"]), fontsize=6)
    lim = [min(one["estimated"].min(), one["measured"].min()) * 0.8, max(one["estimated"].max(), one["measured"].max()) * 1.2]
    ax.plot(lim, lim, linestyle="--", color="gray", label="measured = estimated")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Estimated shuffle volume (MB), nb * 8 * n^2 (uncompressed)")
    ax.set_ylabel("Measured shuffle write (MB, Spark REST API)")
    ax.set_title("Shuffle volume: measured vs analytical estimate")
    ax.legend(fontsize=8); ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = outdir / "shuffle_measured_vs_estimated.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_memory(df: pd.DataFrame, outdir: Path) -> Path:
    spark = df[df["method"] == SPARK]
    numpy_rss = df[df["method"] == NUMPY].groupby("n")["rss_median_mb"].median()
    fig, panels = _panels(spark, "Peak memory (RSS, whole process tree) vs worker slots", "Peak RSS (MB)")
    for nb, ax in panels:
        sub = _sub(spark, nb)
        for i, (n, g) in enumerate(sub.groupby("n")):
            g = g.sort_values("workers")
            ax.errorbar(g["workers"], _num(g, "rss_median_mb"), yerr=iqr_yerr(g, "rss_median_mb", "rss_q25_mb", "rss_q75_mb"),
                        marker="o", capsize=3, color=f"C{i}", label=f"Spark n={n}")
            if n in numpy_rss.index and pd.notna(numpy_rss[n]):
                ax.axhline(numpy_rss[n], color=f"C{i}", linestyle=":", linewidth=1)
        ax.set_xlabel("Worker slots k")
        ax.set_xticks(sorted(sub["workers"].dropna().unique()))
        ax.set_title(f"{int(nb)}x{int(nb)} blocks" if nb is not None else "")
        ax.grid(True, linestyle="--", alpha=0.4)
    panels[0][1].legend(fontsize=7)
    return _finish(fig, outdir / "memory_vs_workers.png")


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot benchmark figures from the summary CSV.")
    parser.add_argument("--input", type=Path, default=Path("results/tables/benchmark_summary.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)

    df = pd.read_csv(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = [plot_time(df, args.output_dir), plot_speedup(df, args.output_dir), plot_efficiency(df, args.output_dir),
               plot_baselines(df, args.output_dir), plot_shuffle(df, args.output_dir), plot_memory(df, args.output_dir)]
    for path in written:
        if path:
            print(f"Saved {path}")


if __name__ == "__main__":
    main()