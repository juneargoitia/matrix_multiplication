from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize raw benchmark CSV.")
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
    group_cols = ["n", "block_size", "workers", "num_partitions"]

    summary = (
        df.groupby(group_cols, as_index=False)
        .agg(
            runs=("run_id", "count"),
            all_verified=("verified_exact", "all"),
            setup_mean_s=("setup_s", "mean"),
            setup_std_s=("setup_s", "std"),
            compute_mean_s=("compute_and_collect_s", "mean"),
            compute_std_s=("compute_and_collect_s", "std"),
            end_to_end_mean_s=("end_to_end_s", "mean"),
            end_to_end_std_s=("end_to_end_s", "std"),
            end_to_end_median_s=("end_to_end_s", "median"),
        )
    )
    summary["mean_s"] = summary["end_to_end_mean_s"]
    summary = summary.fillna(0.0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"Summary saved to {args.output}")


if __name__ == "__main__":
    main()