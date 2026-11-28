from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from collections import defaultdict
import math
from typing import Dict, List, Tuple
import numpy as np

from src.matrix_utils import BlockIndex, BlockMap, assemble_from_blocks, split_into_blocks


def multiply_block_maps(
    blocks_a: BlockMap,
    blocks_b: BlockMap,
    num_blocks: int,
) -> BlockMap:
    partials: Dict[BlockIndex, List[np.ndarray]] = defaultdict(list)

    for (i, k), a_ik in blocks_a.items():
        for j in range(num_blocks):
            b_kj = blocks_b.get((k, j))
            if b_kj is not None:
                partials[(i, j)].append(a_ik @ b_kj)

    blocks_c: BlockMap = {}
    for idx, products in partials.items():
        acc = np.zeros_like(products[0])
        for prod in products:
            acc += prod
        blocks_c[idx] = acc
    return blocks_c


def block_matmul_local(a: np.ndarray, b: np.ndarray, block_size: int) -> np.ndarray:
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Inputs must be square matrices of identical shape.")
    n = a.shape[0]
    num_blocks = math.ceil(n / block_size)

    blocks_a = split_into_blocks(a, block_size)
    blocks_b = split_into_blocks(b, block_size)
    blocks_c = multiply_block_maps(blocks_a, blocks_b, num_blocks)
    return assemble_from_blocks(blocks_c, n, block_size, dtype=blocks_c[(0, 0)].dtype)