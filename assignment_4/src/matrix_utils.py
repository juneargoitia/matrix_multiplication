from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np

BlockIndex = Tuple[int, int]
BlockMap = Dict[BlockIndex, np.ndarray]


def generate_matrix(n: int, seed: int = 42, low: int = 1, high: int = 10) -> np.ndarray:
    if n <= 0:
        raise ValueError("Matrix dimension n must be positive.")
    rng = np.random.default_rng(seed)
    return rng.integers(low, high + 1, size=(n, n), dtype=np.int64)


def generate_pair(n: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    if n <= 0:
        raise ValueError("Matrix dimension n must be positive.")
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 11, size=(n, n), dtype=np.int64)
    b = rng.integers(1, 11, size=(n, n), dtype=np.int64)
    return a, b


def reference_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


def compute_checksums(matrix: np.ndarray) -> Tuple[int, int]:
    trace = int(np.trace(matrix))
    total_sum = int(np.sum(matrix))
    return trace, total_sum


def split_into_blocks(matrix: np.ndarray, block_size: int) -> BlockMap:
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols:
        raise ValueError("Expected a square matrix.")

    num_blocks = math.ceil(n_rows / block_size)
    blocks: BlockMap = {}
    for bi in range(num_blocks):
        r_start = bi * block_size
        r_end = min(r_start + block_size, n_rows)
        for bj in range(num_blocks):
            c_start = bj * block_size
            c_end = min(c_start + block_size, n_cols)
            blocks[(bi, bj)] = np.ascontiguousarray(matrix[r_start:r_end, c_start:c_end])
    return blocks


def assemble_from_blocks(blocks: BlockMap, n: int, block_size: int, dtype=np.int64) -> np.ndarray:
    result = np.zeros((n, n), dtype=dtype)
    for (bi, bj), block in blocks.items():
        r_start = bi * block_size
        c_start = bj * block_size
        r_end = r_start + block.shape[0]
        c_end = c_start + block.shape[1]
        result[r_start:r_end, c_start:c_end] = block
    return result