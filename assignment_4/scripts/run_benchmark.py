from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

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

GENERATOR_TAG = "a3xorshift_v1"
DEFAULT_A3_JSON = PROJECT_ROOT / "data" / "a3_checksums.json"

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
    "rest_available",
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

def block_size_for(n: int, ratio: int) -> int:
    return max(1, math.ceil(n / ratio))

def load_checksum_json(path: Optional[Path]) -> Dict[int, Tuple[int, int]]:
    if path is None or not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(k): (int(v[0]), int(v[1])) for k, v in raw.items()}

def ensure_reference_checksums(sizes: List[int], seed: int) -> Tuple[Dict[int, Tuple[int, int]], Path]:
    cache_path = PROJECT_ROOT / "data" / "cache" / f"ref_checksums_{GENERATOR_TAG}_seed{seed}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    refs = load_checksum_json(cache_path)
    changed = False
    for n in sizes:
        if n in refs:
            continue
        print(f"[setup] computing reference checksums for n={n} (done once, cached) ...", flush=True)
        a, b = generate_pair(n, seed=seed)
        refs[n] = compute_checksums(reference_matmul(a, b))
        changed = True
    if changed:
        cache_path.write_text(json.dumps({str(k): list(v) for k, v in sorted(refs.items())}), encoding="utf-8")
    return refs, cache_path

def load_completed_keys(csv_path: Path) -> set:
    completed = set()
    if not csv_path.exists():
        return completed
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("phase") == "measured" and row.get("status") == "ok":
                completed.add(
                    (
                        str(row["method"]),
                        int(row["n"]),
                        int(row["block_size"]),
                        int(row["workers"]),
                        int(row["repetition"])
                    )
                )
    return completed


def get_next_run_id(csv_path: Path) -> int:
    if not csv_path.exists():
        return 1
    max_id = 0
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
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
        for chid in parent.children(recursive=True):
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

def opt_int(value: Any) -> Any:
    return "" if value is None else int(value)


ENV_MODE = {
    "numpy_int64_seq": "local_single_thread_no_blas",
    "local_block_int64": "local_single_process",
    "spark_block_int64": "local[{w}]_single_jvm_isolated_proc",
}

def failure_payload(method: str, n: int, b_sz: int, workers: int, rep: int, warmup: int,
                    status: str, message: str, note: str) -> Dict[str, Any]:
    is_spark = method == "spark_block_int64"
    return {
        "phase": "measured",
        "warmup_runs_before": warmup,
        "method": method,
        "env_mode": ENV_MODE[method].format(w=workers),
        "n": n,
        "block_size": b_sz,
        "workers": workers,
        "num_partitions": recommended_partitions(n, b_sz, workers) if is_spark else 1,
        "active_k_keys": max(1, math.ceil(n / b_sz)),
        "est_shuffle_mb": round(estimate_shuffle_bytes(n, b_sz) / (1024 ** 2), 2) if is_spark else 0.0,
        "rest_available": False,
        "rest_shuffle_read_bytes": "",
        "rest_shuffle_write_bytes": "",
        "rest_stage_run_time_ms": "",
        "rest_stages_count": "",
        "repetition": rep,
        "setup_s": "",
        "setup_comparable_note": note,
        "spark_action_s": "",
        "end_to_end_s": "",
        "peak_rss_mb": "",
        "trace": "",
        "total_sum": "",
        "verification_mode": "not_checked_due_to_failure",
        "verified_exact": "",
        "matches_a3_checksum": "",
        "status": status,
        "error_message": message,
    }

def verify_candidate(method: str, candidate: np.ndarray, n: int, seed: int,
                        a3_expected: Optional[Tuple[int, int]], ref_cs: Optional[Tuple[int, int]],
                        full_matrix_max_n: int) -> Tuple[str, str, str, Tuple[int, int]]:
    cs = compute_checksums(candidate)
    a3_str = compare_with_a3_checksums(cs, a3_expected)

    if ref_cs is None:
        a, b = generate_pair(n, seed=seed)
        ref_cs = compute_checksums(reference_matmul(a, b))

    if n <= full_matrix_max_n and method != "numpy_int64_seq":
        a, b = generate_pair(n, seed=seed)
        ref_c = reference_matmul(a, b)
        ok = np.array_equal(candidate, ref_c) and cs == compute_checksums(ref_c)
        return "full_matrix_and_checksums", "true" if ok else "false", a3_str, cs

    return "reference_checksums", "true" if cs == ref_cs else "false", a3_str, cs

def execute_single_task_in_process(args: argparse.Namespace) -> Dict[str, Any]:
    method, n, b_sz, workers, rep = args.method, args.n, args.block_size, args.workers, args.repetition
    seed, warmup = args.seed, args.warmup
    a3_map = load_checksum_json(args.a3_checksums)
    ref_map = load_checksum_json(args.ref_checksums)

    active_k = max(1, math.ceil(n / b_sz))
    is_spark = method == "spark_block_int64"
    est_mb = estimate_shuffle_bytes(n, b_sz) / (1024 ** 2) if is_spark else 0.0
    num_parts = recommended_partitions(n, b_sz, workers) if is_spark else 1
    env_mode = ENV_MODE[method].format(w=workers)
    setup_note = "isolated_subprocess_fresh_jvm" if is_spark else "no_jvm"

    a, b = generate_pair(n, seed=seed)
    sampler = RssSampler(interval_s=0.05)
    sampler.start()
    spark = None

    try:
        setup_s = 0.0
        if is_spark:
            t0 = time.perf_counter()
            spark = build_spark_session(master=f"local[{workers}]", app_name=f"N{n}B{b_sz}W{workers}R{rep}",
                                        driver_memory=args.driver_memory)
            setup_s = time.perf_counter() - t0

        def run_once() -> Tuple[np.ndarray, float, Dict[str, Any]]:
            if method == "numpy_int64_seq":
                t = time.perf_counter()
                out = reference_matmul(a, b)
                return out, time.perf_counter() - t, {}
            if method == "local_block_int64":
                t = time.perf_counter()
                out = block_matmul_local(a, b, block_size=b_sz)
                return out, time.perf_counter() - t, {}
            out, t_dict = spark_block_matmul(spark, a, b, block_size=b_sz, workers=workers, num_partitions=num_parts)
            return out, float(t_dict["spark_action_s"]), t_dict

        for _ in range(warmup):
            run_once()

        t_e2e = time.perf_counter()
        result_mat, action_s, t_dict = run_once()
        e2e_s = time.perf_counter() - t_e2e
        peak_rss = max(sampler.stop(), float(t_dict.get("peak_rss_mb", 0.0)))

        v_mode, v_exact, a3_str, cs = verify_candidate(method, result_mat, n, seed, a3_map.get(n),
                                                        ref_map.get(n), args.full_matrix_max_n)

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
            "rest_available": bool(t_dict.get("rest_available", False)),
            "rest_shuffle_read_bytes": opt_int(t_dict.get("rest_shuffle_read_bytes")),
            "rest_shuffle_write_bytes": opt_int(t_dict.get("rest_shuffle_write_bytes")),
            "rest_stage_run_time_ms": opt_int(t_dict.get("rest_stage_run_time_ms")),
            "rest_stages_count": opt_int(t_dict.get("rest_stages_count")),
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
        sampler.stop()
        msg = f"{type(exc).__name__}: {exc}"
        status = "oom" if (isinstance(exc, MemoryError) or "outofmemory" in msg.lower()) else "error"
        return failure_payload(method, n, b_sz, workers, rep, warmup, status, msg, setup_note)
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception:
                pass

def print_drift_report(csv_path: Path) -> None:
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("phase") == "measured" and row.get("status") == "ok" and row.get("spark_action_s"):
                try:
                    rows.append((row["method"], int(row["n"]), int(row["block_size"]), int(row["workers"]),
                                    float(row["elapsed_since_campaign_start_s"]), float(row["spark_action_s"])))
                except (ValueError, KeyError):
                    continue
    groups: Dict[tuple, List[float]] = {}
    for m, n, b, w, _, t in rows:
        groups.setdefault((m, n, b, w), []).append(t)
    ratios = []
    for m, n, b, w, elapsed, t in rows:
        times = groups[(m, n, b, w)]
        if len(times) >= 3 and statistics.median(times) > 0:
            ratios.append((elapsed, t / statistics.median(times)))
    if len(ratios) < 9:
        print("\nDrift check: not enough repeated configurations.")
        return
    ratios.sort()
    third = len(ratios) // 3
    parts = [ratios[:third], ratios[third:2 * third], ratios[2 * third:]]
    meds = [statistics.median(r for _, r in p) for p in parts]
    print("\nDrift check (median of time / the configuration's own median, by third of the campaign):")
    print(f"  first third: {meds[0]:.2f}   middle third: {meds[1]:.2f}   last third: {meds[2]:.2f}")
    if meds[2] / meds[0] > 1.15:
        print("  WARNING: runs became more than 15% slower during the campaign (thermal throttling or background load).")
        print("  Results are not reliable: check power plan / temperature / other programs and run again.")
    else:
        print("  OK: no significant drift.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Subprocess-isolated benchmark orchestrator.")
    p.add_argument("--sizes", type=str, default="400,800,1000,1500,2000",
                    help="Matrix sizes (all must exist in Assignment 3: 100,200,400,800,1000,1500,2000).")
    p.add_argument("--block-ratios", type=str, default="4,12",
                    help="Blocks per dimension r: block_size = ceil(n / r). 12 is divisible by 1,2,3,4 workers.")
    p.add_argument("--workers-list", type=str, default="1,2,3,4", help="Task slots k for local[k] (must include 1).")
    p.add_argument("--driver-memory", type=str, default="2g", help="Spark driver JVM heap.")
    p.add_argument("--max-run-seconds", type=float, default=300.0,
                    help="Hard timeout per child process (JVM start + warm-up + measured run + verification).")
    p.add_argument("--repetitions", type=int, default=5, help="Measured repetitions per configuration.")
    p.add_argument("--warmup", type=int, default=1, help="Warm-up runs inside each child process.")
    p.add_argument("--pause-s", type=float, default=30.0, help="Pause between tasks (cool-down).")
    p.add_argument("--seed", type=int, default=42, help="Seed of the Xorshift32 generator (and of the task order).")
    p.add_argument("--full-matrix-max-n", type=int, default=400, help="Compare the full matrix up to this n.")
    p.add_argument("--a3-checksums", type=Path, default=None,
                    help="JSON with Assignment 3 checksums (default: data/a3_checksums.json if it exists).")
    p.add_argument("--output-csv", type=Path, default=Path("results/tables/benchmark_raw.csv"))
    p.add_argument("--resume", action="store_true", help="Skip tasks already recorded as ok in the CSV.")

    # internal (child process)
    p.add_argument("--single-worker-task", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--method", type=str, default="numpy_int64_seq", help=argparse.SUPPRESS)
    p.add_argument("--n", type=int, default=100, help=argparse.SUPPRESS)
    p.add_argument("--block-size", type=int, default=25, help=argparse.SUPPRESS)
    p.add_argument("--workers", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--repetition", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--result-json", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--ref-checksums", type=Path, default=None, help=argparse.SUPPRESS)
    return p


def main(argv: List[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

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

    if 1 not in workers_list:
        sys.exit("ERROR: --workers-list must include 1 (needed for speedup and efficiency).")

    a3_path = args.a3_checksums if args.a3_checksums is not None else (DEFAULT_A3_JSON if DEFAULT_A3_JSON.exists() else None)
    a3_map = load_checksum_json(a3_path)
    if a3_path is None:
        print("[warning] No Assignment 3 checksums found (run scripts/make_a3_checksums.py): "
                "results will not be cross-checked with A3.")

    # Reference checksums (once per size) and generator sanity check against A3, BEFORE any measurement.
    ref_map, ref_path = ensure_reference_checksums(sizes, args.seed)
    for n in sizes:
        if n in a3_map and ref_map[n] != a3_map[n]:
            sys.exit(f"ERROR: n={n}: the Python generator/product gives {ref_map[n]} but Assignment 3 gives {a3_map[n]}. "
                        "The inputs are not the same as in A3: fix this before measuring.")
    if a3_map:
        print(f"[setup] reference checksums agree with Assignment 3 for sizes {[n for n in sizes if n in a3_map]}")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.output_csv.parent / "_tmp_subproc"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    info = collect_system_info()
    info.update({
        "driver_memory_budget": args.driver_memory,
        "max_run_seconds_budget": args.max_run_seconds,
        "pause_s": args.pause_s,
        "repetitions": args.repetitions,
        "warmup_per_run": args.warmup,
        "sizes": sizes, "block_ratios": ratios, "workers_list": workers_list,
        "isolation_mode": "separate_subprocess_per_run",
        "execution_model_note": ("local[k] runs k task slots inside a single JVM on one physical machine (not k separate "
                                    "hosts). Each run executes in a fresh child process (fresh JVM, fresh RSS)."),
    })
    (args.output_csv.parent / "system_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    tasks: List[Tuple[str, int, int, int, int]] = []
    for n in sizes:
        for rep in range(args.repetitions):
            tasks.append(("numpy_int64_seq", n, n, 1, rep))
        for r in ratios:
            b_sz = block_size_for(n, r)
            for rep in range(args.repetitions):
                tasks.append(("local_block_int64", n, b_sz, 1, rep))
            for w in workers_list:
                for rep in range(args.repetitions):
                    tasks.append(("spark_block_int64", n, b_sz, w, rep))
    random.Random(args.seed).shuffle(tasks)

    completed = load_completed_keys(args.output_csv) if args.resume else set()
    run_counter = get_next_run_id(args.output_csv)
    campaign_t0 = time.perf_counter()
    pending = [t for t in tasks if t not in completed]
    print(f"[campaign] {len(pending)} tasks to run ({len(tasks) - len(pending)} already done). "
          f"Pauses alone: ~{len(pending) * args.pause_s / 3600:.1f} h.", flush=True)

    for idx, (method, n, b_sz, workers, rep) in enumerate(pending, start=1):
        pre_rss = float(get_process_tree_rss_mb()["rss_mb"])
        elapsed = time.perf_counter() - campaign_t0
        res_file = tmp_dir / f"task_{run_counter}.json"
        if res_file.exists():
            res_file.unlink()

        cmd = [sys.executable, "-m", "scripts.run_benchmark", "--single-worker-task",
                "--method", method, "--n", str(n), "--block-size", str(b_sz), "--workers", str(workers),
                "--repetition", str(rep), "--seed", str(args.seed), "--warmup", str(args.warmup),
                "--driver-memory", args.driver_memory, "--full-matrix-max-n", str(args.full_matrix_max_n),
                "--ref-checksums", str(ref_path), "--result-json", str(res_file)]
        if a3_path is not None:
            cmd += ["--a3-checksums", str(a3_path)]

        print(f"[{idx}/{len(pending)}] {method} n={n} b={b_sz} w={workers} rep={rep}", flush=True)
        proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
        try:
            proc.wait(timeout=args.max_run_seconds)
            if res_file.exists():
                payload = json.loads(res_file.read_text(encoding="utf-8"))
            else:
                payload = failure_payload(method, n, b_sz, workers, rep, args.warmup, "error",
                                            f"Subprocess exited with code {proc.returncode} without output.",
                                            "subprocess_exited_without_payload")
        except subprocess.TimeoutExpired:
            kill_process_tree(proc.pid)
            proc.wait()
            payload = failure_payload(method, n, b_sz, workers, rep, args.warmup, "timeout",
                                        f"Subprocess killed after exceeding {args.max_run_seconds:g} s.",
                                        "killed_on_timeout")
        finally:
            if res_file.exists():
                try:
                    res_file.unlink()
                except OSError:
                    pass

        payload["run_id"] = run_counter
        payload["elapsed_since_campaign_start_s"] = round(elapsed, 3)
        payload["pre_run_tree_rss_mb"] = pre_rss
        run_counter += 1
        append_row(args.output_csv, payload)
        if payload.get("status") != "ok":
            print(f"    -> {payload.get('status')}: {str(payload.get('error_message'))[:150]}", flush=True)
        if payload.get("verified_exact") == "false" or payload.get("matches_a3_checksum") == "false":
            print("    -> WARNING: result does not match the reference / Assignment 3 checksum!", flush=True)

        if args.pause_s > 0 and idx < len(pending):
            time.sleep(args.pause_s)

    print(f"\nBenchmark completed. Raw results saved to {args.output_csv}")
    print_drift_report(args.output_csv)


if __name__ == "__main__":
    main()