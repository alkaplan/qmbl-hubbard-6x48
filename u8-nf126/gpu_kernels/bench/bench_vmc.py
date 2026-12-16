"""T4 throughput of the Slater-Jastrow sweep / measure kernels on QMBL-sized lattices."""
import time, sys, os, argparse
import numpy as np
import cupy as cp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hubkern import Lattice, SlaterJastrowGPU
from hubkern.sj import uhf_orbitals


def sync():
    cp.cuda.Device().synchronize()


def run(Lx, Ly, Nup, Ndn, U, tp, B, dtype, pbc=True):
    lat = Lattice(Lx, Ly, pbc=pbc, tp=tp)
    m = SlaterJastrowGPU(lat, Nup, Ndn, U, nwalkers=B, dtype=dtype)
    pu, pd, _ = uhf_orbitals(lat, Nup, Ndn, U, init="random")
    p = m.get_params()
    p[:lat.L * Nup] = pu.ravel(); p[lat.L * Nup:lat.L * (Nup + Ndn)] = pd.ravel(); p[-1] = 0.5
    m.set_params(p); m.init_walkers()
    m.sweep(2); sync()
    ns = 10
    t = time.perf_counter(); m.sweep(ns); sync(); ts = time.perf_counter() - t
    moves = ns * (Nup + Ndn) * B
    m.measure(); sync()
    t = time.perf_counter()
    for _ in range(5): m.measure(gradients=False)
    sync(); tm = (time.perf_counter() - t) / 5
    t = time.perf_counter()
    for _ in range(5): m.measure(gradients=True)
    sync(); tg = (time.perf_counter() - t) / 5
    m.sweep_measure(2); sync()
    t = time.perf_counter()
    for _ in range(5): m.sweep_measure(2, gradients=True)
    sync(); tf = (time.perf_counter() - t) / 5
    acc = float(m.acc.sum()) / float(moves + 14 * (Nup + Ndn) * B)
    print(f"{Lx}x{Ly} N={Nup}+{Ndn} {dtype:>6} B={B:>6}: {moves/ts/1e6:7.1f} M moves/s (acc {acc:.2f}), "
          f"E_loc {B/tm/1e6:6.2f} M/s, E_loc+dlogpsi {B/tg/1e6:6.2f} M/s, fused 2 sweeps+E_loc+dlogpsi {B/tf/1e6:6.2f} M samples/s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=8192)
    a = ap.parse_args()
    for dtype in ("double", "float"):
        run(6, 6, 12, 12, 4.0, 0.0, a.B, dtype)       # square_36 at n=2/3
        run(8, 8, 28, 28, 8.0, -0.2, a.B, dtype)      # 8x8, n=0.875, t'=-0.2
        run(16, 4, 28, 28, 8.0, 0.0, a.B, dtype)      # rectangular stripe geometry
