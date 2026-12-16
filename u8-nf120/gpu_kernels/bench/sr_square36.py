"""SR optimisation of Slater-Jastrow on square_36_P_12_4 (6x6 PBC, 12+12 fermions, U=4, t'=0)."""
import sys, os, time, json, argparse
import numpy as np
import cupy as cp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hubkern import Lattice, SlaterJastrowGPU
from hubkern.sj import uhf_orbitals
from hubkern.opt import sr_step, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=600)
ap.add_argument("--B", type=int, default=4096)
ap.add_argument("--dtype", default="double")
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--out", default="sr_square36.json")
a = ap.parse_args()

lat = Lattice(6, 6, pbc=True)
m = SlaterJastrowGPU(lat, 12, 12, 4.0, nwalkers=a.B, dtype=a.dtype, seed=1)
best = None
for seed in range(8):
    pu, pd, E = uhf_orbitals(lat, 12, 12, 4.0, init="random" if seed else "afm", seed=seed)
    if best is None or E < best[2]:
        best = (pu, pd, E)
print(f"UHF E/site = {best[2]/36:.5f}", flush=True)
p = m.get_params()
p[:36 * 12] = best[0].ravel(); p[36 * 12:36 * 24] = best[1].ravel(); p[-1] = 0.5
m.set_params(p); m.init_walkers(); m.sweep(30)
hist = []
t0 = time.time()
for it in range(a.iters):
    lr = a.lr if it > 20 else a.lr * 0.2
    e, err, var = sr_step(m, nsweeps_between=2, nmeas=4, lr=lr, diag_shift=1e-3, max_norm=0.3)
    hist.append((it, e, err, var))
    if it % 20 == 0:
        print(f"it {it:4d} E/site {e:.5f} +- {err:.5f} var {var:.3f} t {time.time()-t0:.0f}s", flush=True)
E, err = evaluate(m, nblocks=100)
print(f"final E/site = {E:.5f} +- {err:.5f}  ({time.time()-t0:.0f}s total)", flush=True)
json.dump(dict(hist=hist, final=(E, err), params=m.get_params().tolist()), open(a.out, "w"))
