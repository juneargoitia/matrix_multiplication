from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from pyspark.sql import SparkSession

from src.matrix_utils import BlockIndex, BlockMap, assemble_from_blocks, split_into_blocks

BLAS_ENV_VARS: Dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def build_spark_session(
    master: str = "local[*]",
    app_name: str = "Assignment4BlockMatmul",
    extra_conf: Optional[Dict[str, str]] = None,
) -> SparkSession:
    builder = (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.executorEnv.OMP_NUM_THREADS", "1")
        .config("spark.executorEnv.OPENBLAS_NUM_THREADS", "1")
        .config("spark.executorEnv.MKL_NUM_THREADS", "1")
    )
    if extra_conf:
        for key, value in extra_conf.items():
            builder = builder.config(key, value)
    return builder.getOrCreate()


def _init_blas_single_thread() -> None:
    for key, val in BLAS_ENV_VARS.items():
        os.environ[key] = val


def spark_block_matmul(
    spark: SparkSession,
    a: np.ndarray,
    b: np.ndarray,
    block_size: int,
    num_partitions: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Inputs must be square matrices of identical shape.")
    if block_size <= 0:
        raise ValueError("block_size must be positive.")

    import time

    t_start = time.perf_counter()

    n = a.shape[0]
    num_blocks = math.ceil(n / block_size)
    parts = num_partitions if num_partitions is not None else max(1, spark.sparkContext.defaultParallelism)

    blocks_a = split_into_blocks(a, block_size)
    blocks_b = split_into_blocks(b, block_size)

    # Index blocks by shared inner dimension k:
    # A blocks grouped by k -> (k, (i, A_ik))
    # B blocks grouped by k -> (k, (j, B_kj))
    a_by_k: List[Tuple[int, Tuple[int, np.ndarray]]] = [
        (k, (i, blk)) for (i, k), blk in blocks_a.items()
    ]
    b_by_k: List[Tuple[int, Tuple[int, np.ndarray]]] = [
        (k, (j, blk)) for (k, j), blk in blocks_b.items()
    ]

    t_compute_start = time.perf_counter()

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

    t_compute_end = time.perf_counter()

    blocks_c: BlockMap = {idx: blk for idx, blk in result_blocks_list}
    c = assemble_from_blocks(blocks_c, n, block_size, dtype=blocks_c[(0, 0)].dtype)

    t_end = time.perf_counter()

    timings = {
        "compute_and_collect_s": t_compute_end - t_compute_start,
        "end_to_end_s": t_end - t_start,
        "num_blocks_1d": float(num_blocks),
        "num_partitions": float(parts),
    }
    return c, timings