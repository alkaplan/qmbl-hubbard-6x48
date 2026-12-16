"""Lanczos-step E_loc throughput on the 6x48 record state.  Usage: python bench/bench_lanczos.py <stripes dir> [B ...]"""
import os, sys, time
import numpy as np, cupy as cp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
D = sys.argv[1]
from hubkern.stripe import StripeKernel
from hubkern.bfph import one_hop_children
from lanczos.score_ls import load_npz, fortran_to_x
P = load_npz(os.path.join(D, "record_6x48_U8_N132.npz"))
S = np.loadtxt(os.path.join(D, "fortran_samples_400.txt.gz"))
X = np.stack([fortran_to_x(c.astype(int), P["nk"]) for c in S[:, 1:]])
params = {k: np.asarray(P[k]) for k in ("z", "w", "u", "back", "back_site", "b4", "b4_site") if k in P}
if "back_site" in params:
    params.pop("back", None)
K = StripeKernel(P)
for B in [int(b) for b in sys.argv[2:]] or (8, 32, 64):
    Xb = X[np.arange(B) % len(X)]
    K.eloc_lanczos(params, Xb, 0.0); cp.cuda.Device().synchronize()
    nc = len(one_hop_children(K.m)[0])
    t = time.time()
    els, e0, g = K.eloc_lanczos(params, Xb, [-0.01, -0.005, 0.0])
    cp.cuda.Device().synchronize(); dt = time.time() - t
    print(f"B={B}: {B / dt:.1f} E_LS samples/s, {nc / B:.0f} children/sample, {nc / dt:.0f} child E_loc/s; "
          f"E/site at alpha=0: {e0.mean() / 288:.5f}")
