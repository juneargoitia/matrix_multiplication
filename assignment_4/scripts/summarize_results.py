from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
import numpy as np
import pandas as pd

def _clean(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()

def iqr_series(series: pd.Series) -> float:
    clean = _clean(series)
    if len(clean) < 2:
        return float("nan")
    q75, q25 = np.percentile(clean, [75, 25])
    return float(q75 - q25)


def q25_series(series: pd.Series) -> float:
    clean = _clean(series)
    return float(np.percentile(clean, 25)) if not clean.empty else float("nan")


def q75_series(series: pd.Series) -> float:
    clean = _clean(series)
    return float(np.percentile(clean, 75)) if not clean.empty else float("nan")

def tri_state(series: pd.Series) -> str:
    vals = [str(v).strip().lower() for v in series if str(v).strip().lower() in ("true", "false")]
    if not vals:
        return ""
    return "true" if all(v == "true" for v in vals) else "false"

def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize benchmark runs with median/IQR and metrics.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/tables/benchmark_raw.csv")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tables/benchmark_summary.csv")
    )
    args = parser.parse_args(argv)

    df = pd.read_csv(args.input)
    measured = df[df["phase"] == "measured"].copy()
    group_cols = ["method", "env_mode", "n", "block_size", "workers", "active_k_keys", "est_shuffle_mb"]
    
    ok_mask = measured["status"] == "ok"
    status_counts = (
        measured.assign(is_ok=ok_mask, is_fail=~ok_mask)
        .groupby(group_cols, as_index=False, dropna=False)
        .agg(
            total_measured_runs=("run_id", "count"),
            ok_runs=("is_ok", "sum"),
            failed_runs=("is_fail", "sum"),
        )
    )
    ok_df = measured[ok_mask].copy()
    checks = (
        ok_df.groupby(group_cols, as_index=False, dropna=False)
        .agg(
            all_verified=("verified_exact", tri_state),
            a3_checksum_match=("matches_a3_checksum", tri_state),
        )
    )
    failure_kinds = (
        measured[~ok_mask].groupby(group_cols, as_index=False, dropna=False)["status"]
        .agg(lambda s: ";".join(sorted(set(s))))
        .rename(columns={"status": "failure_statuses"})
    )

    numeric_cols = ["setup_s", "spark_action_s", "end_to_end_s", "peak_rss_mb", "rest_shuffle_read_bytes",
                    "rest_shuffle_write_bytes", "rest_stage_run_time_ms", "rest_stages_count"]
    for col in numeric_cols:
        if col in ok_df.columns:
            ok_df[col] = pd.to_numeric(ok_df[col], errors="coerce")
        else:
            ok_df[col] = np.nan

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
        stage_run_time_ms_median=("rest_stage_run_time_ms", "median"),
    )

    summary = status_counts
    for extra in (checks, failure_kinds, agg_df):
        summary = pd.merge(summary, extra, on=group_cols, how="left")

    summary["blocks_per_dim"] = summary["active_k_keys"]
    summary["rel_iqr_action"] = summary["action_iqr_s"] / summary["action_median_s"]
    summary["shuffle_write_mb_median"] = summary["shuffle_write_bytes_median"] / (1024 ** 2)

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
    summary["efficiency_vs_w1"] = summary["speedup_vs_w1"] / summary["workers"].clip(lower=1)
    summary = summary.drop(columns=["t1_action_median_s"])

    is_spark = summary["method"] == "spark_block_int64"
    nb = summary["active_k_keys"].astype(float)
    k = summary["workers"].astype(float).clip(lower=1)
    summary["task_bound_speedup"] = np.where(is_spark, nb / np.ceil(nb / k), np.nan)

    numpy_base = (
        summary[summary["method"] == "numpy_int64_seq"][["n", "action_median_s"]]
        .groupby("n", as_index=False)["action_median_s"].median()
        .rename(columns={"action_median_s": "numpy_seq_median_s"})
    )
    local_base = (
        summary[summary["method"] == "local_block_int64"][["n", "block_size", "action_median_s"]]
        .rename(columns={"action_median_s": "local_block_median_s"})
    )
    summary = summary.merge(numpy_base, on="n", how="left")
    summary = summary.merge(local_base, on=["n", "block_size"], how="left")

    for base_col, name in (("numpy_seq_median_s", "speedup_vs_numpy"), ("local_block_median_s", "speedup_vs_local_block")):
        summary[name] = np.where(
            (summary[base_col] > 0) & (summary["action_median_s"] > 0),
            summary[base_col] / summary["action_median_s"],
            np.nan,
        )
    summary["overhead_vs_numpy_s"] = summary["action_median_s"] - summary["numpy_seq_median_s"]
    summary["overhead_vs_local_block_s"] = summary["action_median_s"] - summary["local_block_median_s"]
    summary["median_s"] = summary["action_median_s"]

    summary = summary.sort_values(["n", "method", "block_size", "workers"]).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"Summary saved to {args.output}")

    bad = summary[(summary["all_verified"] == "false") | (summary["a3_checksum_match"] == "false")]
    if len(bad):
        print("WARNING: some configurations failed verification:")
        print(bad[["method", "n", "block_size", "workers", "all_verified", "a3_checksum_match"]].to_string(index=False))
    failed = summary[summary["failed_runs"] > 0]
    if len(failed):
        print(f"NOTE: {int(failed['failed_runs'].sum())} failed run(s) (timeouts / errors) in "
                f"{len(failed)} configuration(s); they are excluded from the medians.")


if __name__ == "__main__":
    main()