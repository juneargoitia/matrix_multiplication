from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
import numpy as np
import pandas as pd

def iqr_series(series: pd.Series) -> float:
    clean = series.dropna()
    if len(clean) < 2:
        return float("nan")
    q75, q25 = np.percentile(clean, [75, 25])
    return float(q75 - q25)


def q25_series(series: pd.Series) -> float:
    clean = series.dropna()
    if clean.empty:
        return float("nan")
    return float(np.percentile(clean, 25))


def q75_series(series: pd.Series) -> float:
    clean = series.dropna()
    if clean.empty:
        return float("nan")
    return float(np.percentile(clean, 75))

def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize benchmark runs with median/IQR and metrics.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/tables/benchmark_raw.csv"),
        help="Input raw CSV path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tables/benchmark_summary.csv"),
        help="Output summary CSV path.",
    )
    args = parser.parse_args(argv)

    df = pd.read_csv(args.input)
    measured = df[df["phase"] == "measured"].copy()
    group_cols = ["method", "env_mode", "n", "block_size", "workers", "active_k_keys", "est_shuffle_mb"]
    
    status_counts = (
        measured.assign(
            is_ok=measured["status"] == "ok",
            is_fail=measured["status"] != "ok",
        )
        .groupby(group_cols, as_index=False, dropna=False)
        .agg(
            total_measured_runs=("run_id", "count"),
            ok_runs=("is_ok", "sum"),
            failed_runs=("is_fail", "sum"),
            all_verified=("verified_exact", lambda s: bool(s.dropna().all()) if len(s.dropna()) > 0 else False),
        )
    )

    ok_df = measured[measured["status"] == "ok"].copy()
    for col in [
        "setup_s",
        "spark_action_s",
        "end_to_end_s",
        "peak_rss_mb",
        "rest_shuffle_read_bytes",
        "rest_shuffle_write_bytes",
    ]:
        if col in ok_df.columns:
            ok_df[col] = pd.to_numeric(ok_df[col], errors="coerce")

    agg_df = ok_df.groupby(group_cols, as_index=False, dropna=False).agg(
        setup_median_s=("setup_s", "median"),
        setup_iqr_s=("setup_s", iqr_series),
        action_median_s=("spark_action_s", "median"),
        action_iqr_s=("spark_action_s", iqr_series),
        action_q25_s=("spark_action_s", q25_series),
        action_q75_s=("spark_action_s", q75_series),
        end_to_end_median_s=("end_to_end_s", "median"),
        end_to_end_iqr_s=("end_to_end_s", iqr_series),
        end_to_end_q25_s=("end_to_end_s", q25_series),
        end_to_end_q75_s=("end_to_end_s", q75_series),
        rss_median_mb=("peak_rss_mb", "median"),
        rss_iqr_mb=("peak_rss_mb", iqr_series),
        rss_q25_mb=("peak_rss_mb", q25_series),
        rss_q75_mb=("peak_rss_mb", q75_series),
        shuffle_read_bytes_median=("rest_shuffle_read_bytes", "median"),
        shuffle_write_bytes_median=("rest_shuffle_write_bytes", "median"),
    )

    summary = pd.merge(status_counts, agg_df, on=group_cols, how="left")

    summary["weak_scaling_n_over_w_cuberoot"] = summary["n"] / (summary["workers"].clip(lower=1) ** (1.0 / 3.0))

    w1_df = (
        summary[summary["workers"] == 1][["method", "n", "block_size", "action_median_s"]]
        .rename(columns={"action_median_s": "t1_action_median_s"})
    )
    summary = summary.merge(w1_df, on=["method", "n", "block_size"], how="left")
    summary["speedup_vs_w1"] = np.where(
        (summary["t1_action_median_s"] > 0) & (summary["action_median_s"] > 0),
        summary["t1_action_median_s"] / summary["action_median_s"],
        np.nan,
    )
    summary["efficiency_vs_w1"] = np.where(
        summary["workers"] > 0,
        summary["speedup_vs_w1"] / summary["workers"],
        np.nan,
    )
    summary = summary.drop(columns=["t1_action_median_s"])

    numpy_base = (
        summary[summary["method"] == "numpy_int64_seq"][["n", "action_median_s"]]
        .groupby("n", as_index=False)["action_median_s"]
        .median()
        .rename(columns={"action_median_s": "numpy_seq_median_s"})
    )
    local_base = (
        summary[summary["method"] == "local_block_int64"][["n", "block_size", "action_median_s"]]
        .rename(columns={"action_median_s": "local_block_median_s"})
    )

    summary = summary.merge(numpy_base, on="n", how="left")
    summary = summary.merge(local_base, on=["n", "block_size"], how="left")

    summary["speedup_vs_numpy"] = np.where(
        (summary["numpy_seq_median_s"] > 0) & (summary["action_median_s"] > 0),
        summary["numpy_seq_median_s"] / summary["action_median_s"],
        np.nan,
    )
    summary["speedup_vs_local_block"] = np.where(
        (summary["local_block_median_s"] > 0) & (summary["action_median_s"] > 0),
        summary["local_block_median_s"] / summary["action_median_s"],
        np.nan,
    )
    summary["overhead_vs_numpy_s"] = summary["action_median_s"] - summary["numpy_seq_median_s"]
    summary["overhead_vs_local_block_s"] = summary["action_median_s"] - summary["local_block_median_s"]
    summary["median_s"] = summary["action_median_s"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"Summary saved to {args.output}")


if __name__ == "__main__":
    main()