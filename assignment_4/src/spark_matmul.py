from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from pyspark.sql import SparkSession

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.matrix_utils import BlockIndex, BlockMap, assemble_from_blocks, split_into_blocks
from src.system_info import get_process_tree_rss_mb, query_spark_rest_metrics

BLAS_ENV_VARS: Dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

class RssSampler:

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.peak_rss_mb: float = 0.0
        self.samples_mb: List[float] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            info = get_process_tree_rss_mb()
            rss = float(info["rss_mb"])
            self.samples_mb.append(rss)
            if rss > self.peak_rss_mb:
                self.peak_rss_mb = rss
            self._stop_event.wait(self.interval_s)

    def start(self) -> None:
        info = get_process_tree_rss_mb()
        self.peak_rss_mb = float(info["rss_mb"])
        self.samples_mb.append(self.peak_rss_mb)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        info = get_process_tree_rss_mb()
        final_rss = float(info["rss_mb"])
        if final_rss > self.peak_rss_mb:
            self.peak_rss_mb = final_rss
        return self.peak_rss_mb


def _configure_pyspark_python_env() -> str:
    python_exe = sys.executable
    os.environ.setdefault("PYSPARK_PYTHON", python_exe)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", python_exe)
    return python_exe


def build_spark_session(
    master: str = "local[1]",
    app_name: str = "Assignment4BlockMatmul",
    driver_memory: str = "2g",
    extra_conf: Optional[Dict[str, str]] = None,
) -> SparkSession:
    python_exe = _configure_pyspark_python_env()

    builder = (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.driver.memory", driver_memory)
        .config("spark.ui.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.pyspark.python", python_exe)
        .config("spark.pyspark.driver.python", python_exe)
        .config("spark.executorEnv.PYSPARK_PYTHON", python_exe)
        .config("spark.executorEnv.OMP_NUM_THREADS", "1")
        .config("spark.executorEnv.OPENBLAS_NUM_THREADS", "1")
        .config("spark.executorEnv.MKL_NUM_THREADS", "1")
    )
    if extra_conf:
        for key, value in extra_conf.items():
            builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _init_blas_single_thread() -> None:
    for key, val in BLAS_ENV_VARS.items():
        os.environ[key] = val


def estimate_shuffle_bytes(n: int, block_size: int) -> int:
    nb = math.ceil(n / block_size)
    return int(nb * 8 * (n**2))


def recommended_partitions(n: int, block_size: int, workers: int) -> int:
    nb = max(1, math.ceil(n / block_size))
    total_out = nb * nb
    target = max(nb, 4 * max(1, workers))
    return max(1, min(target, max(total_out, 4 * max(1, workers))))


def spark_block_matmul(
    spark: SparkSession,
    a: np.ndarray,
    b: np.ndarray,
    block_size: int,
    workers: int = 1,
    num_partitions: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Inputs must be square matrices of identical shape.")
    if block_size <= 0:
        raise ValueError("block_size must be positive.")

    sampler = RssSampler(interval_s=0.05)
    sampler.start()
    t_start = time.perf_counter()

    try:
        n = a.shape[0]
        num_blocks_1d = math.ceil(n / block_size)
        parts = (
            num_partitions
            if num_partitions is not None
            else recommended_partitions(n, block_size, workers)
        )
        parts = max(1, parts)

        blocks_a = split_into_blocks(a, block_size)
        blocks_b = split_into_blocks(b, block_size)

        a_by_k: List[Tuple[int, Tuple[int, np.ndarray]]] = [
            (k, (i, blk)) for (i, k), blk in blocks_a.items()
        ]
        b_by_k: List[Tuple[int, Tuple[int, np.ndarray]]] = [
            (k, (j, blk)) for (k, j), blk in blocks_b.items()
        ]

        ui_url = spark.sparkContext.uiWebUrl
        rest_before = query_spark_rest_metrics(ui_url)   # outside the timed region

        t_action_start = time.perf_counter()

        rdd_a = spark.sparkContext.parallelize(a_by_k, numSlices=parts)
        rdd_b = spark.sparkContext.parallelize(b_by_k, numSlices=parts)

        def emit_partial_products(record):
            _init_blas_single_thread()
            _k, (a_list, b_list) = record
            partials: List[Tuple[BlockIndex, np.ndarray]] = []
            for i, a_ik in a_list:
                for j, b_kj in b_list:
                    partials.append(((i, j), a_ik @ b_kj))
            return partials

        def add_blocks(acc: np.ndarray, nxt: np.ndarray) -> np.ndarray:
            _init_blas_single_thread()
            return acc + nxt

        result_blocks_list = (
            rdd_a.cogroup(rdd_b, numPartitions=parts)
            .flatMap(emit_partial_products)
            .reduceByKey(add_blocks, numPartitions=parts)
            .collect()
        )

        t_action_end = time.perf_counter()

        blocks_c: BlockMap = {idx: blk for idx, blk in result_blocks_list}
        c = assemble_from_blocks(blocks_c, n, block_size, dtype=blocks_c[(0, 0)].dtype)
        t_end = time.perf_counter()
        
        rest_after = query_spark_rest_metrics(ui_url)
        for _ in range(10):
            if rest_after["rest_available"] and rest_after["stages_count"] > rest_before["stages_count"]:
                break
            time.sleep(0.2)
            rest_after = query_spark_rest_metrics(ui_url)
    finally:
        peak_rss_mb = sampler.stop()

    timings = {
        "spark_action_s": t_action_end - t_action_start,
        "end_to_end_s": t_end - t_start,
        "num_blocks_1d": float(num_blocks_1d),
        "active_k_keys": float(num_blocks_1d),
        "num_partitions": float(parts),
        "est_shuffle_mb": float(estimate_shuffle_bytes(n, block_size) / (1024**2)),
        "peak_rss_mb": peak_rss_mb,
    }
    rest_ok = bool(
        rest_before["rest_available"]
        and rest_after["rest_available"]
        and rest_after["stages_count"] > rest_before["stages_count"]
    )
    timings["rest_available"] = rest_ok
    if rest_ok:
        timings["rest_shuffle_read_bytes"] = rest_after["shuffle_read_bytes"] - rest_before["shuffle_read_bytes"]
        timings["rest_shuffle_write_bytes"] = rest_after["shuffle_write_bytes"] - rest_before["shuffle_write_bytes"]
        timings["rest_stage_run_time_ms"] = rest_after["stage_run_time_ms_sum"] - rest_before["stage_run_time_ms_sum"]
        timings["rest_stages_count"] = rest_after["stages_count"] - rest_before["stages_count"]
    else:
        for key in ("rest_shuffle_read_bytes", "rest_shuffle_write_bytes", "rest_stage_run_time_ms", "rest_stages_count"):
            timings[key] = None
    return c, timings