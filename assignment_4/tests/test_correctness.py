from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.block_matmul import block_matmul_local
from src.matrix_utils import compare_with_a3_checksums, compute_checksums, generate_pair, reference_matmul

A3_CHECKSUMS = {
    64: (124175, 7926400),
    200: (1215214, 243054717),
    400: (4855338, 1942665391),
}

def test_hand_computed_2x2() -> None:
    a = np.array([[1, 2], [3, 4]], dtype=np.int64)
    b = np.array([[5, 6], [7, 8]], dtype=np.int64)
    expected = np.array([[19, 22], [43, 50]], dtype=np.int64)

    for block_size in (1, 2, 4):
        result = block_matmul_local(a, b, block_size)
        assert np.array_equal(result, expected), f"Failed 2x2 test with block_size={block_size}"


def test_identity_and_zero() -> None:
    n = 15
    a, _ = generate_pair(n, seed=42, cache_dir=None)
    eye = np.eye(n, dtype=np.int64)
    zeros = np.zeros((n, n), dtype=np.int64)

    assert np.array_equal(block_matmul_local(a, eye, block_size=4), a)
    assert np.array_equal(block_matmul_local(eye, a, block_size=4), a)
    assert np.array_equal(block_matmul_local(a, zeros, block_size=4), zeros)


def test_non_divisible_dimensions() -> None:
    for n in (7, 16, 33, 64):
        a, b = generate_pair(n, seed=42, cache_dir=None)
        expected = reference_matmul(a, b)
        exp_trace, exp_sum = compute_checksums(expected)

        for block_size in (3, 8, 16, 64):
            result = block_matmul_local(a, b, block_size)
            res_trace, res_sum = compute_checksums(result)
            assert np.array_equal(result, expected), f"Mismatch for n={n}, b={block_size}"
            assert (res_trace, res_sum) == (exp_trace, exp_sum)


def test_generator_and_product_match_assignment_3() -> None:
    """The Python generator must reproduce the exact inputs of Assignment 3."""
    for n, expected_cs in A3_CHECKSUMS.items():
        a, b = generate_pair(n, seed=42, cache_dir=None)
        assert a.min() >= 1 and a.max() <= 10 and b.min() >= 1 and b.max() <= 10
        cs = compute_checksums(reference_matmul(a, b))
        assert cs == expected_cs, f"n={n}: got {cs}, Assignment 3 gives {expected_cs}"
        assert compare_with_a3_checksums(cs, expected_cs) == "true"


def test_block_matmul_matches_assignment_3() -> None:
    for n, expected_cs in A3_CHECKSUMS.items():
        a, b = generate_pair(n, seed=42, cache_dir=None)
        for ratio in (4, 12):
            block_size = -(-n // ratio)
            cs = compute_checksums(block_matmul_local(a, b, block_size))
            assert cs == expected_cs, f"n={n}, block={block_size}: got {cs}, expected {expected_cs}"


def test_compare_with_a3_checksums_values() -> None:
    assert compare_with_a3_checksums((1, 2), (1, 2)) == "true"
    assert compare_with_a3_checksums((1, 2), (1, 3)) == "false"
    assert compare_with_a3_checksums((1, 2), None) == ""


def main() -> None:
    test_hand_computed_2x2()
    test_identity_and_zero()
    test_non_divisible_dimensions()
    test_generator_and_product_match_assignment_3()
    test_block_matmul_matches_assignment_3()
    test_compare_with_a3_checksums_values()
    print("All correctness tests passed.")


if __name__ == "__main__":
    main()