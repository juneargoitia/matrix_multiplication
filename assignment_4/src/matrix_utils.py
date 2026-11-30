from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
BlockIndex = Tuple[int, int]
BlockMap = Dict[BlockIndex, np.ndarray]

UINT32_MASK = 0xFFFFFFFF
TWO_POW_32 = float(1 << 32)

class Xorshift32:

    def __init__(self, seed: int = 42) -> None:
        state = seed & UINT32_MASK
        self.state: int = state if state != 0 else 0x9E3779B9

    def next_u32(self) -> int:
        x = self.state & UINT32_MASK
        x ^= (x << 13) & UINT32_MASK
        x ^= (x >> 17) & UINT32_MASK
        x ^= (x << 5) & UINT32_MASK
        self.state = x
        return x

    def u32_to_1_to_10(self, u: int) -> int:
        val = int(math.floor((u / TWO_POW_32) * 10.0)) + 1
        return min(10, max(1, val))


def generate_pair(
    n: int,
    seed: int = 42,
    cache_dir: Optional[Path] = Path("data/cache"),
) -> Tuple[np.ndarray, np.ndarray]:
    if n <= 0:
        raise ValueError("Matrix dimension n must be positive.")

    gen_tag = "a3xorshift_v1"
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"pair_{gen_tag}_n{n}_seed{seed}.npz"
        if cache_file.exists():
            data = np.load(cache_file)
            return data["a"], data["b"]

    rng = Xorshift32(seed=seed)
    a = np.empty((n, n), dtype=np.int64)
    b = np.empty((n, n), dtype=np.int64)

    for i in range(n):
        for j in range(n):
            u_a = rng.next_u32()
            u_b = rng.next_u32()
            _u_prob = rng.next_u32()
            a[i, j] = rng.u32_to_1_to_10(u_a)
            b[i, j] = rng.u32_to_1_to_10(u_b)

    if cache_dir is not None:
        np.savez_compressed(cache_file, a=a, b=b)

    return a, b


def reference_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


def compute_checksums(matrix: np.ndarray) -> Tuple[int, int]:
    trace = int(np.trace(matrix, dtype=np.int64))
    total_sum = int(np.sum(matrix, dtype=np.int64))
    return trace, total_sum


def compare_with_a3_checksums(
    actual: Tuple[int, int],
    a3_expected: Optional[Tuple[int, int]],
) -> str:
    if a3_expected is None:
        return ""
    return "true" if actual == a3_expected else "false"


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