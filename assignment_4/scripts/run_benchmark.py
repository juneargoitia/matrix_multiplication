from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List

import numpy as np

from src.matrix_utils import compute_checksums, generate_pair, reference_matmul
from src.spark_matmul import build_spark_session, spark_block_matmul
from src.system_info import collect_system_info

RAW_COLUMNS = [
    "run_id",
    "phase",
    "n",
    "block_size",
    "workers",
    "num_partitions",
    "repetition",
    "setup_s",
    "compute_and_collect_s",
    "end_to_end_s",
    "trace",
    "total_sum",
    "verified_exact",
]


def parse_int_list(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def append_row(csv_path: Path, row: Dict[str, Any]) -> None:
    file_exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run reproducible Spark block matmul benchmarks.")
    parser.add_argument("--sizes", type=str, default="64,128,256", help="Comma-separated matrix sizes n.")
    parser.add_argument("--block-sizes", type=str, default="16,32,64", help="Comma-separated block sizes b.")
    parser.add_argument("--workers-list", type=str, default="2,4", help="Comma-separated local[k] worker counts.")
    parser.add_argument("--repetitions", type=int, default=3, help="Measured repetitions per configuration.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs discarded from measurements.")
    parser.add_argument("--pause-s", type=float, default=1.0, help="Pause in seconds between runs.")
    parser.add_argument("--seed", type=int, default=42, help="Base deterministic seed.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/tables/benchmark_raw.csv"),
        help="Output path for raw run measurements.",
    )
    args = parser.parse_args(argv)

    sizes = parse_int_list(args.sizes)
    block_sizes = parse_int_list(args.block_sizes)
    workers_list = parse_int_list(args.workers_list)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    sys_info_path = args.output_csv.parent / "system_info.json"
    sys_info_path.write_text(json.dumps(collect_system_info(), indent=2), encoding="utf-8")

    pairs_by_n: Dict[int, tuple[np.ndarray, np.ndarray, tuple[int, int]]] = {}
    for n in sizes:
        a, b = generate_pair(n, seed=args.seed)
        ref_c = reference_matmul(a, b)
        pairs_by_n[n] = (a, b, compute_checksums(ref_c))

    configs = [
        (n, b_sz, w, rep)
        for n in sizes
        for b_sz in block_sizes
        for w in workers_list
        for rep in range(args.repetitions)
    ]
    rng = random.Random(args.seed)
    rng.shuffle(configs)

    run_counter = 0

    for n, b_sz, workers, rep in configs:
        a, b, expected_checksums = pairs_by_n[n]
        num_parts = max(workers, (n // b_sz) ** 2) if n >= b_sz else workers

        # Measure SparkSession startup (setup) separately
        t_setup_start = time.perf_counter()
        spark = build_spark_session(master=f"local[{workers}]", app_name=f"BenchN{n}B{b_sz}W{workers}")
        setup_s = time.perf_counter() - t_setup_start

        try:
            for _ in range(args.warmup):
                spark_block_matmul(spark, a, b, block_size=b_sz, num_partitions=num_parts)

            c_res, timings = spark_block_matmul(spark, a, b, block_size=b_sz, num_partitions=num_parts)
            actual_checksums = compute_checksums(c_res)
            verified = actual_checksums == expected_checksums

            run_counter += 1
            append_row(
                args.output_csv,
                {
                    "run_id": run_counter,
                    "phase": "measured",
                    "n": n,
                    "block_size": b_sz,
                    "workers": workers,
                    "num_partitions": num_parts,
                    "repetition": rep,
                    "setup_s": round(setup_s, 6),
                    "compute_and_collect_s": round(timings["compute_and_collect_s"], 6),
                    "end_to_end_s": round(timings["end_to_end_s"], 6),
                    "trace": actual_checksums[0],
                    "total_sum": actual_checksums[1],
                    "verified_exact": verified,
                },
            )
        finally:
            spark.stop()

        if args.pause_s > 0:
            time.sleep(args.pause_s)

    print(f"Benchmark completed. Raw results saved to {args.output_csv}")


if __name__ == "__main__":
    main()