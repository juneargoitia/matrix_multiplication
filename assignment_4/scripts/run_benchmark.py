from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

import numpy as np

from src.block_matmul import block_matmul_local
from src.matrix_utils import (
    compare_with_a3_checksums,
    compute_checksums,
    generate_pair,
    reference_matmul,
)
from src.spark_matmul import (
    RssSampler,
    build_spark_session,
    estimate_shuffle_bytes,
    spark_block_matmul,
)
from src.system_info import collect_system_info, query_spark_rest_api

RAW_COLUMNS = [
    "run_id",
    "phase",
    "warmup_runs_before",
    "method",
    "env_mode",
    "n",
    "block_size",
    "workers",
    "num_partitions",
    "active_k_keys",
    "est_shuffle_mb",
    "repetition",
    "jvm_session_index",
    "setup_s",
    "setup_comparable_note",
    "spark_action_s",
    "end_to_end_s",
    "peak_rss_mb",
    "trace",
    "total_sum",
    "full_matrix_checked",
    "verified_exact",
    "matches_a3_checksum",
    "status",
    "error_message",
]


def parse_int_list(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]

def load_a3_checksums(path: Optional[Path]) -> Dict[int, Tuple[int, int]]:
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): (int(v[0]), int(v[1])) for k, v in raw.items()}

def load_completed_keys(csv_path: Path) -> Set[Tuple[str, int, int, int, int]]:
    completed: Set[Tuple[str, int, int, int, int]] = set()
    if not csv_path.exists():
        return completed
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("phase") == "measured" and row.get("status") == "ok":
                completed.add(
                    (
                        str(row["method"]),
                        int(row["n"]),
                        int(row["block_size"]),
                        int(row["workers"]),
                        int(row["repetition"]),
                    )
                )
    return completed


def get_next_run_id(csv_path: Path) -> int:
    if not csv_path.exists():
        return 1
    max_id = 0
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                max_id = max(max_id, int(row.get("run_id", 0)))
            except ValueError:
                continue
    return max_id + 1

def append_row(csv_path: Path, row: Dict[str, Any]) -> None:
    file_exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def verify_result(
    candidate: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    n: int,
    a3_expected: Optional[Tuple[int, int]],
    full_matrix_max_n: int = 512,
) -> Tuple[bool, bool, Optional[bool], Tuple[int, int]]:
    """Verify exactness via checksums and (for small n) full matrix reference product."""
    cs = compute_checksums(candidate)
    full_checked = n <= full_matrix_max_n
    if full_checked:
        ref_c = reference_matmul(a, b)
        ref_cs = compute_checksums(ref_c)
        exact = (cs == ref_cs) and np.array_equal(candidate, ref_c)
    else:
        exact = True
    a3_match = compare_with_a3_checksums(cs, a3_expected)
    return full_checked, exact, a3_match, cs


def run_with_timeout(fn, timeout_s: float):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(fn)
        return fut.result(timeout=timeout_s)


def classify_error(exc: BaseException) -> Tuple[str, str]:
    msg = f"{type(exc).__name__}: {exc}"
    lowered = msg.lower()
    if isinstance(exc, (TimeoutError, concurrent.futures.TimeoutError)):
        return "timeout", msg
    if isinstance(exc, MemoryError) or "outofmemory" in lowered or "heap space" in lowered:
        return "oom", msg
    return "error", msg


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run reproducible baselines + Spark benchmarks.")
    parser.add_argument("--sizes", type=str, default="256,512,1024", help="Comma-separated matrix sizes n.")
    parser.add_argument(
        "--block-ratios",
        type=str,
        default="2,4,8",
        help="Divisors r so block_size = max(1, n // r).",
    )
    parser.add_argument(
        "--workers-list",
        type=str,
        default="1,2,3,4",
        help="Worker slot counts k for local[k] (include 1 for speedup/efficiency).",
    )
    parser.add_argument("--driver-memory", type=str, default="2g", help="Spark driver JVM heap (e.g. 2g, 4g).")
    parser.add_argument(
        "--max-run-seconds",
        type=float,
        default=120.0,
        help="Time budget per run before timing out.",
    )
    parser.add_argument("--repetitions", type=int, default=5, help="Measured repetitions per config (default 5).")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs before each measured run.")
    parser.add_argument(
        "--pause-s",
        type=float,
        default=30.0,
        help="Pause in seconds between runs to mitigate thermal drift (default 30s).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic Xorshift32 seed.")
    parser.add_argument(
        "--full-matrix-max-n",
        type=int,
        default=512,
        help="Compare full dense matrix product when n <= this threshold.",
    )
    parser.add_argument(
        "--a3-checksums",
        type=Path,
        default=None,
        help="Optional JSON file with A3 checksums per n.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/tables/benchmark_raw.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (method, n, block_size, workers, repetition) already recorded as ok in CSV.",
    )
    args = parser.parse_args(argv)

    sizes = parse_int_list(args.sizes)
    ratios = parse_int_list(args.block_ratios)
    workers_list = parse_int_list(args.workers_list)
    a3_map = load_a3_checksums(args.a3_checksums)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    sys_info = collect_system_info()
    sys_info["driver_memory_budget"] = args.driver_memory
    sys_info["max_run_seconds_budget"] = args.max_run_seconds
    sys_info["default_pause_s"] = args.pause_s
    sys_info["execution_model_note"] = (
        "local[k] runs k task slots inside a single JVM on one physical machine (not k separate hosts). "
        "First SparkSession startup launches a cold JVM; later startups in the same process can reuse/attach to a warm JVM."
    )
    (args.output_csv.parent / "system_info.json").write_text(
        json.dumps(sys_info, indent=2), encoding="utf-8"
    )

    completed = load_completed_keys(args.output_csv) if args.resume else set()
    run_counter = get_next_run_id(args.output_csv)
    jvm_session_index = 0
    rng = random.Random(args.seed)

    numpy_tasks = [(n, rep) for n in sizes for rep in range(args.repetitions)]
    rng.shuffle(numpy_tasks)

    for n, rep in numpy_tasks:
        key = ("numpy_int64_seq", n, n, 1, rep)
        if key in completed:
            continue

        a, b = generate_pair(n, seed=args.seed)
        sampler = RssSampler(interval_s=0.05)
        sampler.start()
        try:
            for w_idx in range(args.warmup):
                _ = run_with_timeout(lambda: reference_matmul(a, b), args.max_run_seconds)
                run_counter += 1
                append_row(
                    args.output_csv,
                    {
                        "run_id": run_counter,
                        "phase": "warmup",
                        "warmup_runs_before": w_idx,
                        "method": "numpy_int64_seq",
                        "env_mode": "local_single_thread_no_blas",
                        "n": n,
                        "block_size": n,
                        "workers": 1,
                        "num_partitions": 1,
                        "active_k_keys": 1,
                        "est_shuffle_mb": 0.0,
                        "repetition": rep,
                        "jvm_session_index": 0,
                        "setup_s": 0.0,
                        "setup_comparable_note": "no_jvm",
                        "spark_action_s": 0.0,
                        "end_to_end_s": 0.0,
                        "peak_rss_mb": sampler.peak_rss_mb,
                        "trace": "",
                        "total_sum": "",
                        "full_matrix_checked": False,
                        "verified_exact": "",
                        "matches_a3_checksum": "",
                        "status": "ok",
                        "error_message": "",
                    },
                )

            t0 = time.perf_counter()
            c_np = run_with_timeout(lambda: reference_matmul(a, b), args.max_run_seconds)
            dt = time.perf_counter() - t0
            peak_rss = sampler.stop()
            full_chk, exact, a3_match, cs = verify_result(
                c_np, a, b, n, a3_map.get(n), args.full_matrix_max_n
            )
            run_counter += 1
            append_row(
                args.output_csv,
                {
                    "run_id": run_counter,
                    "phase": "measured",
                    "warmup_runs_before": args.warmup,
                    "method": "numpy_int64_seq",
                    "env_mode": "local_single_thread_no_blas",
                    "n": n,
                    "block_size": n,
                    "workers": 1,
                    "num_partitions": 1,
                    "active_k_keys": 1,
                    "est_shuffle_mb": 0.0,
                    "repetition": rep,
                    "jvm_session_index": 0,
                    "setup_s": 0.0,
                    "setup_comparable_note": "no_jvm",
                    "spark_action_s": round(dt, 6),
                    "end_to_end_s": round(dt, 6),
                    "peak_rss_mb": peak_rss,
                    "trace": cs[0],
                    "total_sum": cs[1],
                    "full_matrix_checked": full_chk,
                    "verified_exact": exact,
                    "matches_a3_checksum": a3_match if a3_match is not None else "",
                    "status": "ok",
                    "error_message": "",
                },
            )
        except BaseException as exc:
            peak_rss = sampler.stop()
            status, err_msg = classify_error(exc)
            run_counter += 1
            append_row(
                args.output_csv,
                {
                    "run_id": run_counter,
                    "phase": "measured",
                    "warmup_runs_before": args.warmup,
                    "method": "numpy_int64_seq",
                    "env_mode": "local_single_thread_no_blas",
                    "n": n,
                    "block_size": n,
                    "workers": 1,
                    "num_partitions": 1,
                    "active_k_keys": 1,
                    "est_shuffle_mb": 0.0,
                    "repetition": rep,
                    "jvm_session_index": 0,
                    "setup_s": 0.0,
                    "setup_comparable_note": "no_jvm",
                    "spark_action_s": "",
                    "end_to_end_s": "",
                    "peak_rss_mb": peak_rss,
                    "trace": "",
                    "total_sum": "",
                    "full_matrix_checked": False,
                    "verified_exact": False,
                    "matches_a3_checksum": "",
                    "status": status,
                    "error_message": err_msg,
                },
            )
        if args.pause_s > 0:
            time.sleep(args.pause_s)

    local_tasks = [
        (n, max(1, n // r), rep)
        for n in sizes
        for r in ratios
        for rep in range(args.repetitions)
    ]
    rng.shuffle(local_tasks)

    for n, b_sz, rep in local_tasks:
        key = ("local_block_int64", n, b_sz, 1, rep)
        if key in completed:
            continue

        a, b = generate_pair(n, seed=args.seed)
        active_k = max(1, (n + b_sz - 1) // b_sz)
        sampler = RssSampler(interval_s=0.05)
        sampler.start()
        try:
            for w_idx in range(args.warmup):
                _ = run_with_timeout(
                    lambda: block_matmul_local(a, b, block_size=b_sz), args.max_run_seconds
                )
                run_counter += 1
                append_row(
                    args.output_csv,
                    {
                        "run_id": run_counter,
                        "phase": "warmup",
                        "warmup_runs_before": w_idx,
                        "method": "local_block_int64",
                        "env_mode": "local_single_process",
                        "n": n,
                        "block_size": b_sz,
                        "workers": 1,
                        "num_partitions": 1,
                        "active_k_keys": active_k,
                        "est_shuffle_mb": 0.0,
                        "repetition": rep,
                        "jvm_session_index": 0,
                        "setup_s": 0.0,
                        "setup_comparable_note": "no_jvm",
                        "spark_action_s": 0.0,
                        "end_to_end_s": 0.0,
                        "peak_rss_mb": sampler.peak_rss_mb,
                        "trace": "",
                        "total_sum": "",
                        "full_matrix_checked": False,
                        "verified_exact": "",
                        "matches_a3_checksum": "",
                        "status": "ok",
                        "error_message": "",
                    },
                )

            t0 = time.perf_counter()
            c_loc = run_with_timeout(
                lambda: block_matmul_local(a, b, block_size=b_sz), args.max_run_seconds
            )
            dt = time.perf_counter() - t0
            peak_rss = sampler.stop()
            full_chk, exact, a3_match, cs = verify_result(
                c_loc, a, b, n, a3_map.get(n), args.full_matrix_max_n
            )
            run_counter += 1
            append_row(
                args.output_csv,
                {
                    "run_id": run_counter,
                    "phase": "measured",
                    "warmup_runs_before": args.warmup,
                    "method": "local_block_int64",
                    "env_mode": "local_single_process",
                    "n": n,
                    "block_size": b_sz,
                    "workers": 1,
                    "num_partitions": 1,
                    "active_k_keys": active_k,
                    "est_shuffle_mb": 0.0,
                    "repetition": rep,
                    "jvm_session_index": 0,
                    "setup_s": 0.0,
                    "setup_comparable_note": "no_jvm",
                    "spark_action_s": round(dt, 6),
                    "end_to_end_s": round(dt, 6),
                    "peak_rss_mb": peak_rss,
                    "trace": cs[0],
                    "total_sum": cs[1],
                    "full_matrix_checked": full_chk,
                    "verified_exact": exact,
                    "matches_a3_checksum": a3_match if a3_match is not None else "",
                    "status": "ok",
                    "error_message": "",
                },
            )
        except BaseException as exc:
            peak_rss = sampler.stop()
            status, err_msg = classify_error(exc)
            run_counter += 1
            append_row(
                args.output_csv,
                {
                    "run_id": run_counter,
                    "phase": "measured",
                    "warmup_runs_before": args.warmup,
                    "method": "local_block_int64",
                    "env_mode": "local_single_process",
                    "n": n,
                    "block_size": b_sz,
                    "workers": 1,
                    "num_partitions": 1,
                    "active_k_keys": active_k,
                    "est_shuffle_mb": 0.0,
                    "repetition": rep,
                    "jvm_session_index": 0,
                    "setup_s": 0.0,
                    "setup_comparable_note": "no_jvm",
                    "spark_action_s": "",
                    "end_to_end_s": "",
                    "peak_rss_mb": peak_rss,
                    "trace": "",
                    "total_sum": "",
                    "full_matrix_checked": False,
                    "verified_exact": False,
                    "matches_a3_checksum": "",
                    "status": status,
                    "error_message": err_msg,
                },
            )
        if args.pause_s > 0:
            time.sleep(args.pause_s)

    spark_tasks = [
        (n, max(1, n // r), w, rep)
        for n in sizes
        for r in ratios
        for w in workers_list
        for rep in range(args.repetitions)
    ]
    rng.shuffle(spark_tasks)

    for n, b_sz, workers, rep in spark_tasks:
        key = ("spark_block_int64", n, b_sz, workers, rep)
        if key in completed:
            continue

        a, b = generate_pair(n, seed=args.seed)
        est_mb = estimate_shuffle_bytes(n, b_sz) / (1024**2)
        active_k = max(1, (n + b_sz - 1) // b_sz)
        jvm_session_index += 1
        setup_note = "cold_jvm_launch" if jvm_session_index == 1 else "warm_or_reused_jvm_in_process"

        spark = None
        sampler = RssSampler(interval_s=0.05)
        sampler.start()
        try:
            t_setup_start = time.perf_counter()
            spark = run_with_timeout(
                lambda: build_spark_session(
                    master=f"local[{workers}]",
                    app_name=f"BenchN{n}B{b_sz}W{workers}",
                    driver_memory=args.driver_memory,
                ),
                args.max_run_seconds,
            )
            setup_s = time.perf_counter() - t_setup_start

            for w_idx in range(args.warmup):
                _ = run_with_timeout(
                    lambda: spark_block_matmul(spark, a, b, block_size=b_sz, num_partitions=active_k),
                    args.max_run_seconds,
                )
                run_counter += 1
                append_row(
                    args.output_csv,
                    {
                        "run_id": run_counter,
                        "phase": "warmup",
                        "warmup_runs_before": w_idx,
                        "method": "spark_block_int64",
                        "env_mode": f"local[{workers}]_single_jvm",
                        "n": n,
                        "block_size": b_sz,
                        "workers": workers,
                        "num_partitions": active_k,
                        "active_k_keys": active_k,
                        "est_shuffle_mb": round(est_mb, 2),
                        "repetition": rep,
                        "jvm_session_index": jvm_session_index,
                        "setup_s": round(setup_s, 6),
                        "setup_comparable_note": setup_note,
                        "spark_action_s": 0.0,
                        "end_to_end_s": 0.0,
                        "peak_rss_mb": sampler.peak_rss_mb,
                        "trace": "",
                        "total_sum": "",
                        "full_matrix_checked": False,
                        "verified_exact": "",
                        "matches_a3_checksum": "",
                        "status": "ok",
                        "error_message": "",
                    },
                )

            c_sp, timings = run_with_timeout(
                lambda: spark_block_matmul(spark, a, b, block_size=b_sz, num_partitions=active_k),
                args.max_run_seconds,
            )
            _ = query_spark_rest_api()
            peak_rss = max(sampler.stop(), float(timings.get("peak_rss_mb", 0.0)))
            full_chk, exact, a3_match, cs = verify_result(
                c_sp, a, b, n, a3_map.get(n), args.full_matrix_max_n
            )

            run_counter += 1
            append_row(
                args.output_csv,
                {
                    "run_id": run_counter,
                    "phase": "measured",
                    "warmup_runs_before": args.warmup,
                    "method": "spark_block_int64",
                    "env_mode": f"local[{workers}]_single_jvm",
                    "n": n,
                    "block_size": b_sz,
                    "workers": workers,
                    "num_partitions": int(timings["num_partitions"]),
                    "active_k_keys": active_k,
                    "est_shuffle_mb": round(est_mb, 2),
                    "repetition": rep,
                    "jvm_session_index": jvm_session_index,
                    "setup_s": round(setup_s, 6),
                    "setup_comparable_note": setup_note,
                    "spark_action_s": round(timings["spark_action_s"], 6),
                    "end_to_end_s": round(timings["end_to_end_s"], 6),
                    "peak_rss_mb": peak_rss,
                    "trace": cs[0],
                    "total_sum": cs[1],
                    "full_matrix_checked": full_chk,
                    "verified_exact": exact,
                    "matches_a3_checksum": a3_match if a3_match is not None else "",
                    "status": "ok",
                    "error_message": "",
                },
            )
        except BaseException as exc:
            peak_rss = sampler.stop()
            status, err_msg = classify_error(exc)
            run_counter += 1
            append_row(
                args.output_csv,
                {
                    "run_id": run_counter,
                    "phase": "measured",
                    "warmup_runs_before": args.warmup,
                    "method": "spark_block_int64",
                    "env_mode": f"local[{workers}]_single_jvm",
                    "n": n,
                    "block_size": b_sz,
                    "workers": workers,
                    "num_partitions": active_k,
                    "active_k_keys": active_k,
                    "est_shuffle_mb": round(est_mb, 2),
                    "repetition": rep,
                    "jvm_session_index": jvm_session_index,
                    "setup_s": "",
                    "setup_comparable_note": setup_note,
                    "spark_action_s": "",
                    "end_to_end_s": "",
                    "peak_rss_mb": peak_rss,
                    "trace": "",
                    "total_sum": "",
                    "full_matrix_checked": False,
                    "verified_exact": False,
                    "matches_a3_checksum": "",
                    "status": status,
                    "error_message": err_msg,
                },
            )
        finally:
            if spark is not None:
                try:
                    spark.stop()
                except Exception:
                    pass

        if args.pause_s > 0:
            time.sleep(args.pause_s)

    print(f"Benchmark completed. Raw results saved to {args.output_csv}")


if __name__ == "__main__":
    main()