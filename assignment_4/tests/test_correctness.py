from __future__ import annotations

import numpy as np

from src.block_matmul import block_matmul_local
from src.matrix_utils import compute_checksums, generate_pair, reference_matmul


def test_hand_computed_2x2() -> None:
    a = np.array([[1, 2], [3, 4]], dtype=np.int64)
    b = np.array([[5, 6], [7, 8]], dtype=np.int64)
    expected = np.array([[19, 22], [43, 50]], dtype=np.int64)

    for block_size in (1, 2, 4):
        result = block_matmul_local(a, b, block_size)
        assert np.array_equal(result, expected), f"Failed 2x2 test with block_size={block_size}"


def test_identity_and_zero() -> None:
    n = 15
    a, _ = generate_pair(n, seed=42)
    eye = np.eye(n, dtype=np.int64)
    zeros = np.zeros((n, n), dtype=np.int64)

    assert np.array_equal(block_matmul_local(a, eye, block_size=4), a)
    assert np.array_equal(block_matmul_local(eye, a, block_size=4), a)
    assert np.array_equal(block_matmul_local(a, zeros, block_size=4), zeros)


def test_non_divisible_dimensions() -> None:
    for n in (7, 16, 33, 64):
        a, b = generate_pair(n, seed=42)
        expected = reference_matmul(a, b)
        exp_trace, exp_sum = compute_checksums(expected)

        for block_size in (3, 8, 16, 64):
            result = block_matmul_local(a, b, block_size)
            res_trace, res_sum = compute_checksums(result)
            assert np.array_equal(result, expected), f"Mismatch for n={n}, b={block_size}"
            assert (res_trace, res_sum) == (exp_trace, exp_sum)


def main() -> None:
    test_hand_computed_2x2()
    test_identity_and_zero()
    test_non_divisible_dimensions()
    print("All correctness tests passed.")


if __name__ == "__main__":
    main()