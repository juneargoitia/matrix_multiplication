from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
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
import psutil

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
    recommended_partitions,
    spark_block_matmul,
)
from src.system_info import collect_system_info, get_process_tree_rss_mb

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
    "rest_shuffle_read_bytes",
    "rest_shuffle_write_bytes",
    "rest_stage_run_time_ms",
    "rest_stages_count",
    "repetition",
    "elapsed_since_campaign_start_s",
    "pre_run_tree_rss_mb",
    "setup_s",
    "setup_comparable_note",
    "spark_action_s",
    "end_to_end_s",
    "peak_rss_mb",
    "trace",
    "total_sum",
    "verification_mode",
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

def kill_process_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for ch in children:
            try:
                ch.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        try:
            parent.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass


def verify_candidate(
    method: str,
    candidate: np.ndarray,
    n: int,
    seed: int,
    a3_expected: Optional[Tuple[int, int]],
    full_matrix_max_n: int,
) -> Tuple[str, str, str, Tuple[int, int]]:
    cs = compute_checksums(candidate)
    a3_str = compare_with_a3_checksums(cs, a3_expected)

    if method == "numpy_int64_seq":
        if a3_expected is not None:
            return "a3_checksum_only", a3_str, a3_str, cs
        return "baseline_reference_unverified", "", "", cs

    a, b = generate_pair(n, seed=seed)
    if n <= full_matrix_max_n:
        ref_c = reference_matmul(a, b)
        ref_cs = compute_checksums(ref_c)
        is_ok = (cs == ref_cs) and np.array_equal(candidate, ref_c)
        return "full_matrix_and_checksums", "true" if is_ok else "false", a3_str, cs

    ref_c = reference_matmul(a, b)
    ref_cs = compute_checksums(ref_c)
    is_cs_ok = cs == ref_cs
    return "checksums_only", "true" if is_cs_ok else "false", a3_str, cs


def execute_single_task_in_process(args: argparse.Namespace) -> Dict[str, Any]:
    method = args.method
    n = args.n
    b_sz = args.block_size
    workers = args.workers
    rep = args.repetition
    seed = args.seed
    warmup = args.warmup
    driver_memory = args.driver_memory
    full_matrix_max_n = args.full_matrix_max_n
    a3_map = load_a3_checksums(args.a3_checksums)

    active_k = max(1, (n + b_sz - 1) // b_sz)
    est_mb = estimate_shuffle_bytes(n, b_sz) / (1024**2) if method == "spark_block_int64" else 0.0
    num_parts = (
        recommended_partitions(n, b_sz, workers) if method == "spark_block_int64" else 1
    )

    env_mode = {
        "numpy_int64_seq": "local_single_thread_no_blas",
        "local_block_int64": "local_single_process",
        "spark_block_int64": f"local[{workers}]_single_jvm_isolated_proc",
    }[method]

    a, b = generate_pair(n, seed=seed)
    sampler = RssSampler(interval_s=0.05)
    sampler.start()
    spark = None

    try:
        setup_s = 0.0
        setup_note = "isolated_subprocess_fresh_jvm" if method == "spark_block_int64" else "no_jvm"

        if method == "spark_block_int64":
            t_setup0 = time.perf_counter()
            spark = build_spark_session(
                master=f"local[{workers}]",
                app_name=f"SubprocN{n}B{b_sz}W{workers}R{rep}",
                driver_memory=driver_memory,
            )
            setup_s = time.perf_counter() - t_setup0

        def run_once() -> Tuple[np.ndarray, float, Dict[str, float]]:
            if method == "numpy_int64_seq":
                t0 = time.perf_counter()
                out = reference_matmul(a, b)
                dt = time.perf_counter() - t0
                return out, dt, {}
            if method == "local_block_int64":
                t0 = time.perf_counter()
                out = block_matmul_local(a, b, block_size=b_sz)
                dt = time.perf_counter() - t0
                return out, dt, {}
            assert spark is not None
            out, t_dict = spark_block_matmul(
                spark, a, b, block_size=b_sz, workers=workers, num_partitions=num_parts
            )
            return out, float(t_dict["spark_action_s"]), t_dict

        for _ in range(warmup):
            _ = run_once()

        t_e2e0 = time.perf_counter()
        result_mat, action_s, t_dict = run_once()
        e2e_s = time.perf_counter() - t_e2e0
        peak_rss = max(sampler.stop(), float(t_dict.get("peak_rss_mb", 0.0)))

        v_mode, v_exact, a3_str, cs = verify_candidate(
            method, result_mat, n, seed, a3_map.get(n), full_matrix_max_n
        )

        return {
            "phase": "measured",
            "warmup_runs_before": warmup,
            "method": method,
            "env_mode": env_mode,
            "n": n,
            "block_size": b_sz,
            "workers": workers,
            "num_partitions": int(t_dict.get("num_partitions", num_parts)),
            "active_k_keys": active_k,
            "est_shuffle_mb": round(est_mb, 2),
            "rest_shuffle_read_bytes": int(t_dict.get("rest_shuffle_read_bytes", 0)),
            "rest_shuffle_write_bytes": int(t_dict.get("rest_shuffle_write_bytes", 0)),
            "rest_stage_run_time_ms": int(t_dict.get("rest_stage_run_time_ms", 0)),
            "rest_stages_count": int(t_dict.get("rest_stages_count", 0)),
            "repetition": rep,
            "setup_s": round(setup_s, 6),
            "setup_comparable_note": setup_note,
            "spark_action_s": round(action_s, 6),
            "end_to_end_s": round(e2e_s, 6),
            "peak_rss_mb": peak_rss,
            "trace": cs[0],
            "total_sum": cs[1],
            "verification_mode": v_mode,
            "verified_exact": v_exact,
            "matches_a3_checksum": a3_str,
            "status": "ok",
            "error_message": "",
        }
    except BaseException as exc:
        peak_rss = sampler.stop()
        msg = f"{type(exc).__name__}: {exc}"
        status = "oom" if (isinstance(exc, MemoryError) or "outofmemory" in msg.lower()) else "error"
        return {
            "phase": "measured",
            "warmup_runs_before": warmup,
            "method": method,
            "env_mode": env_mode,
            "n": n,
            "block_size": b_sz,
            "workers": workers,
            "num_partitions": num_parts,
            "active_k_keys": active_k,
            "est_shuffle_mb": round(est_mb, 2),
            "rest_shuffle_read_bytes": 0,
            "rest_shuffle_write_bytes": 0,
            "rest_stage_run_time_ms": 0,
            "rest_stages_count": 0,
            "repetition": rep,
            "setup_s": "",
            "setup_comparable_note": setup_note,
            "spark_action_s": "",
            "end_to_end_s": "",
            "peak_rss_mb": peak_rss,
            "trace": "",
            "total_sum": "",
            "verification_mode": "not_checked_due_to_failure",
            "verified_exact": "",
            "matches_a3_checksum": "",
            "status": status,
            "error_message": msg,
        }
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Subprocess-isolated benchmark orchestrator.")
    parser.add_argument(
        "--sizes",
        type=str,
        default="400,800,1000,1500,2000",
        help="A3-aligned sizes (default: 400,800,1000,1500,2000; subset of 100..2000).",
    )
    parser.add_argument(
        "--block-ratios",
        type=str,
        default="4,8,16",
        help="Divisors r so block_size = max(1, n // r); gives >= 4 keys k.",
    )
    parser.add_argument(
        "--workers-list",
        type=str,
        default="1,2,3,4",
        help="Worker slot counts k for local[k] (1 is required for speedup/efficiency).",
    )
    parser.add_argument("--driver-memory", type=str, default="2g", help="Spark driver JVM heap.")
    parser.add_argument("--max-run-seconds", type=float, default=120.0, help="Hard timeout per subprocess.")
    parser.add_argument("--repetitions", type=int, default=5, help="Measured repetitions per config.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs inside each child process.")
    parser.add_argument("--pause-s", type=float, default=30.0, help="Pause between tasks (default 30s).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic Xorshift32 seed.")
    parser.add_argument("--full-matrix-max-n", type=int, default=400, help="Full matrix check up to n.")
    parser.add_argument("--a3-checksums", type=Path, default=None, help="Optional JSON of A3 checksums.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/tables/benchmark_raw.csv"),
        help="Output raw CSV path.",
    )
    parser.add_argument("--resume", action="store_true", help="Skip already completed measured tasks.")

    # Internal child-process invocation arguments
    parser.add_argument("--single-worker-task", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", type=str, default="numpy_int64_seq", help=argparse.SUPPRESS)
    parser.add_argument("--n", type=int, default=100, help=argparse.SUPPRESS)
    parser.add_argument("--block-size", type=int, default=25, help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--repetition", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--result-json", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: List[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.single_worker_task:
        payload = execute_single_task_in_process(args)
        if args.result_json is not None:
            args.result_json.write_text(json.dumps(payload), encoding="utf-8")
        else:
            print(json.dumps(payload))
        return

    sizes = parse_int_list(args.sizes)
    ratios = parse_int_list(args.block_ratios)
    workers_list = parse_int_list(args.workers_list)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.output_csv.parent / "_tmp_subproc"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sys_info = collect_system_info()
    sys_info["driver_memory_budget"] = args.driver_memory
    sys_info["max_run_seconds_budget"] = args.max_run_seconds
    sys_info["default_pause_s"] = args.pause_s
    sys_info["isolation_mode"] = "separate_subprocess_per_run"
    sys_info["execution_model_note"] = (
        "local[k] runs k task slots inside a single JVM on one physical machine (not k separate hosts). "
        "Each run executes in a fresh child process to avoid RSS carryover and JVM reuse."
    )
    (args.output_csv.parent / "system_info.json").write_text(
        json.dumps(sys_info, indent=2), encoding="utf-8"
    )

    # Interleave all methods into a single shuffled task queue
    tasks: List[Tuple[str, int, int, int, int]] = []
    for n in sizes:
        for rep in range(args.repetitions):
            tasks.append(("numpy_int64_seq", n, n, 1, rep))
        for r in ratios:
            b_sz = max(1, n // r)
            for rep in range(args.repetitions):
                tasks.append(("local_block_int64", n, b_sz, 1, rep))
            for w in workers_list:
                for rep in range(args.repetitions):
                    tasks.append(("spark_block_int64", n, b_sz, w, rep))

    rng = random.Random(args.seed)
    rng.shuffle(tasks)

    completed = load_completed_keys(args.output_csv) if args.resume else set()
    run_counter = get_next_run_id(args.output_csv)
    campaign_t0 = time.perf_counter()

    for idx, (method, n, b_sz, workers, rep) in enumerate(tasks):
        if (method, n, b_sz, workers, rep) in completed:
            continue

        pre_rss = float(get_process_tree_rss_mb()["rss_mb"])
        elapsed_since_start = time.perf_counter() - campaign_t0
        res_file = tmp_dir / f"task_{idx}_{method}_n{n}_b{b_sz}_w{workers}_r{rep}.json"
        if res_file.exists():
            res_file.unlink()

        cmd = [
            sys.executable,
            "-m",
            "scripts.run_benchmark",
            "--single-worker-task",
            "--method",
            method,
            "--n",
            str(n),
            "--block-size",
            str(b_sz),
            "--workers",
            str(workers),
            "--repetition",
            str(rep),
            "--seed",
            str(args.seed),
            "--warmup",
            str(args.warmup),
            "--driver-memory",
            args.driver_memory,
            "--full-matrix-max-n",
            str(args.full_matrix_max_n),
            "--result-json",
            str(res_file),
        ]
        if args.a3_checksums is not None:
            cmd.extend(["--a3-checksums", str(args.a3_checksums)])

        proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
        try:
            proc.wait(timeout=args.max_run_seconds)
            if res_file.exists():
                payload = json.loads(res_file.read_text(encoding="utf-8"))
            else:
                payload = {
                    "phase": "measured",
                    "warmup_runs_before": args.warmup,
                    "method": method,
                    "env_mode": "isolated_subprocess",
                    "n": n,
                    "block_size": b_sz,
                    "workers": workers,
                    "num_partitions": recommended_partitions(n, b_sz, workers),
                    "active_k_keys": max(1, (n + b_sz - 1) // b_sz),
                    "est_shuffle_mb": round(estimate_shuffle_bytes(n, b_sz) / (1024**2), 2),
                    "rest_shuffle_read_bytes": 0,
                    "rest_shuffle_write_bytes": 0,
                    "rest_stage_run_time_ms": 0,
                    "rest_stages_count": 0,
                    "repetition": rep,
                    "setup_s": "",
                    "setup_comparable_note": "subprocess_exited_without_payload",
                    "spark_action_s": "",
                    "end_to_end_s": "",
                    "peak_rss_mb": pre_rss,
                    "trace": "",
                    "total_sum": "",
                    "verification_mode": "not_checked_due_to_failure",
                    "verified_exact": "",
                    "matches_a3_checksum": "",
                    "status": "error",
                    "error_message": f"Subprocess exited with code {proc.returncode} without JSON output.",
                }
        except subprocess.TimeoutExpired:
            kill_process_tree(proc.pid)
            proc.wait()
            payload = {
                "phase": "measured",
                "warmup_runs_before": args.warmup,
                "method": method,
                "env_mode": "isolated_subprocess",
                "n": n,
                "block_size": b_sz,
                "workers": workers,
                "num_partitions": recommended_partitions(n, b_sz, workers),
                "active_k_keys": max(1, (n + b_sz - 1) // b_sz),
                "est_shuffle_mb": round(estimate_shuffle_bytes(n, b_sz) / (1024**2), 2),
                "rest_shuffle_read_bytes": 0,
                "rest_shuffle_write_bytes": 0,
                "rest_stage_run_time_ms": 0,
                "rest_stages_count": 0,
                "repetition": rep,
                "setup_s": "",
                "setup_comparable_note": "killed_on_timeout",
                "spark_action_s": "",
                "end_to_end_s": "",
                "peak_rss_mb": pre_rss,
                "trace": "",
                "total_sum": "",
                "verification_mode": "not_checked_due_to_failure",
                "verified_exact": "",
                "matches_a3_checksum": "",
                "status": "timeout",
                "error_message": f"Subprocess killed after exceeding {args.max_run_seconds}s.",
            }
        finally:
            if res_file.exists():
                try:
                    res_file.unlink()
                except OSError:
                    pass

        payload["run_id"] = run_counter
        payload["elapsed_since_campaign_start_s"] = round(elapsed_since_start, 3)
        payload["pre_run_tree_rss_mb"] = pre_rss
        run_counter += 1
        append_row(args.output_csv, payload)

        if args.pause_s > 0:
            time.sleep(args.pause_s)

    print(f"Benchmark completed. Raw results saved to {args.output_csv}")


if __name__ == "__main__":
    main()