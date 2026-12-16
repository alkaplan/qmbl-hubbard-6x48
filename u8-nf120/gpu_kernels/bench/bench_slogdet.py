"""T4 benchmark: batched slogdet (warp kernel) vs cupy.linalg.slogdet (cuSOLVER/cuBLAS) vs jnp.linalg.slogdet."""
import time, sys, os
import numpy as np
import cupy as cp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hubkern import batched_slogdet


def timeit(f, reps=10):
    f(); cp.cuda.Device().synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        f()
    cp.cuda.Device().synchronize()
    return (time.perf_counter() - t) / reps


def main():
    try:
        import jax, jax.numpy as jnp
        jsl = jax.jit(jnp.linalg.slogdet)
    except Exception:
        jax = None
    print(f"{'n':>3} {'batch':>8} {'dtype':>7} {'warp ms':>9} {'cupy ms':>9} {'jax ms':>9} {'Mdet/s':>8}")
    for n in (12, 18, 24, 32):
        for B in (65536, 262144):
            for dt in (np.float32, np.float64):
                A = cp.asarray(np.random.default_rng(0).standard_normal((B, n, n), dtype=np.float32).astype(dt))
                tw = timeit(lambda: batched_slogdet(A))
                tc = timeit(lambda: cp.linalg.slogdet(A), reps=3)
                tj = float("nan")
                if jax is not None:
                    Aj = jnp.asarray(cp.asnumpy(A))
                    tj = timeit(lambda: jax.block_until_ready(jsl(Aj)), reps=3)
                print(f"{n:>3} {B:>8} {np.dtype(dt).name:>7} {tw*1e3:9.2f} {tc*1e3:9.2f} {tj*1e3:9.2f} {B/tw/1e6:8.2f}", flush=True)
                del A


if __name__ == "__main__":
    main()
