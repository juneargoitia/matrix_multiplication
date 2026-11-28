from __future__ import annotations

import numpy as np

from src.block_matmul import block_matmul_local
from src.matrix_utils import compute_checksums, generate_pair, reference_matmul
from src.spark_matmul import build_spark_session, spark_block_matmul


def run_spark_correctness_tests() -> None:
    spark = build_spark_session(master="local[2]", app_name="TestSparkBlockMatmul")
    try:
        for n in (2, 7, 16, 33):
            a, b = generate_pair(n, seed=42)
            expected = reference_matmul(a, b)
            local_res = block_matmul_local(a, b, block_size=4)
            exp_trace, exp_sum = compute_checksums(expected)

            for block_size in (2, 4, 8):
                spark_res, _ = spark_block_matmul(spark, a, b, block_size=block_size, num_partitions=2)
                s_trace, s_sum = compute_checksums(spark_res)
                assert np.array_equal(spark_res, expected), f"Mismatch vs reference for n={n}, b={block_size}"
                assert np.array_equal(spark_res, local_res), f"Mismatch vs local for n={n}, b={block_size}"
                assert (s_trace, s_sum) == (exp_trace, exp_sum)

        n = 15
        a, _ = generate_pair(n, seed=42)
        eye = np.eye(n, dtype=np.int64)
        zeros = np.zeros((n, n), dtype=np.int64)

        res_eye, _ = spark_block_matmul(spark, a, eye, block_size=4, num_partitions=2)
        res_zeros, _ = spark_block_matmul(spark, a, zeros, block_size=4, num_partitions=2)

        assert np.array_equal(res_eye, a)
        assert np.array_equal(res_zeros, zeros)

        print("All PySpark block matmul correctness tests passed.")
    finally:
        spark.stop()


if __name__ == "__main__":
    run_spark_correctness_tests()