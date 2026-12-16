"""Batched sign/log|det| for many small (n <= 32) matrices: one warp per matrix."""
import cupy as cp
from .sj import module


def batched_slogdet(A, accum="double", warps_per_block=8):
    """A: cupy array (..., n, n) float32/float64 (C-contiguous). Returns (sign, logabsdet).

    Accepts any DLPack producer too (e.g. a JAX array) via cupy.from_dlpack."""
    if not isinstance(A, cp.ndarray):
        A = cp.from_dlpack(A)
    A = cp.ascontiguousarray(A)
    n = A.shape[-1]
    assert A.shape[-2] == n and n <= 32
    batch = A.shape[:-2]
    if n == 0:
        return cp.ones(batch, dtype=cp.float64), cp.zeros(batch, dtype=cp.float64)
    B = int(A.size // (n * n))
    in_t = {cp.dtype(cp.float32): "float", cp.dtype(cp.float64): "double"}[A.dtype]
    k = module(accum, 32, in_t).get_function("batched_slogdet")
    rdt = cp.float64 if accum == "double" else cp.float32
    sign = cp.empty(B, dtype=rdt)
    logabs = cp.empty(B, dtype=rdt)
    esize = 8 if accum == "double" else 4
    while warps_per_block > 1 and warps_per_block * (n * n + n) * esize > 48 * 1024:
        warps_per_block //= 2
    smem = warps_per_block * (n * n + n) * esize
    grid = min((B + warps_per_block - 1) // warps_per_block, 40 * 32)
    k((max(grid, 1),), (32 * warps_per_block,), (A, cp.int32(n), cp.int64(B), sign, logabs), shared_mem=smem)
    return sign.reshape(batch), logabs.reshape(batch)
