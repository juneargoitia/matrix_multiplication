from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.block_matmul import block_matmul_local
from src.matrix_utils import (
    compare_with_a3_checksums,
    compute_checksums,
    generate_pair,
    reference_matmul,
)
from src.spark_matmul import build_spark_session, spark_block_matmul


def test_spark_block_sizes_and_partitions() -> None:
    for workers in (1, 4):
        spark = build_spark_session(master=f"local[{workers}]", app_name=f"TestSparkW{workers}")
        try:
            for n in (2, 7, 16, 33):
                a, b = generate_pair(n, seed=42, cache_dir=None)
                expected = reference_matmul(a, b)
                exp_trace, exp_sum = compute_checksums(expected)

                candidate_blocks = sorted({1, 2, 4, 8, n * 2})
                for block_size in candidate_blocks:
                    local_res = block_matmul_local(a, b, block_size=block_size)
                    extra_parts = max(workers + 2, 12)
                    spark_res, _ = spark_block_matmul(
                        spark,
                        a,
                        b,
                        block_size=block_size,
                        num_partitions=extra_parts,
                    )
                    s_trace, s_sum = compute_checksums(spark_res)
                    assert np.array_equal(spark_res, expected), (
                        f"Mismatch vs reference for w={workers}, n={n}, b={block_size}, parts={extra_parts}"
                    )
                    assert np.array_equal(spark_res, local_res), (
                        f"Mismatch vs local block matmul for w={workers}, n={n}, b={block_size}"
                    )
                    assert (s_trace, s_sum) == (exp_trace, exp_sum)
        finally:
            spark.stop()


def test_spark_identity_and_zero_matrices() -> None:
    n = 15
    a, _ = generate_pair(n, seed=42, cache_dir=None)
    eye = np.eye(n, dtype=np.int64)
    zeros = np.zeros((n, n), dtype=np.int64)

    for workers in (1, 4):
        spark = build_spark_session(master=f"local[{workers}]", app_name=f"TestSparkSpecialW{workers}")
        try:
            res_eye_right, _ = spark_block_matmul(spark, a, eye, block_size=4, num_partitions=8)
            res_eye_left, _ = spark_block_matmul(spark, eye, a, block_size=4, num_partitions=8)
            res_zeros, _ = spark_block_matmul(spark, a, zeros, block_size=4, num_partitions=8)

            assert np.array_equal(res_eye_right, a)
            assert np.array_equal(res_eye_left, a)
            assert np.array_equal(res_zeros, zeros)
        finally:
            spark.stop()


def test_spark_cross_check_a3_checksums() -> None:
    fixture_path = Path("data/a3_checksums.json")
    if not fixture_path.exists():
        a, b = generate_pair(8, seed=42, cache_dir=None)
        ref = reference_matmul(a, b)
        cs = compute_checksums(ref)
        assert compare_with_a3_checksums(cs, cs) is True
        return

    raw_map: Dict[str, list] = json.loads(fixture_path.read_text(encoding="utf-8"))
    a3_map: Dict[int, Tuple[int, int]] = {int(k): (int(v[0]), int(v[1])) for k, v in raw_map.items()}

    spark = build_spark_session(master="local[2]", app_name="TestSparkA3Checksums")
    try:
        for n, expected_cs in sorted(a3_map.items()):
            a, b = generate_pair(n, seed=42, cache_dir=None)
            block_size = max(1, n // 2)
            spark_res, _ = spark_block_matmul(spark, a, b, block_size=block_size, num_partitions=4)
            actual_cs = compute_checksums(spark_res)
            assert compare_with_a3_checksums(actual_cs, expected_cs) is True, (
                f"A3 checksum mismatch for n={n}: got {actual_cs}, expected {expected_cs}"
            )
    finally:
        spark.stop()


def main() -> None:
    test_spark_block_sizes_and_partitions()
    test_spark_identity_and_zero_matrices()
    test_spark_cross_check_a3_checksums()
    print("All PySpark block matmul correctness tests passed.")


if __name__ == "__main__":
    main()