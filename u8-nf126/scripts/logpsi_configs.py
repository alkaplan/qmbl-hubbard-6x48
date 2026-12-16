"""Configurations for `op_verify.py logpsi-check`: equilibrated samples plus random reshuffles with the same filling,
log psi evaluated from scratch (no cached updates) by the GPU kernel."""
import argparse, os, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "gpu_kernels"), os.path.join(here, "..", "state")]
from sjb import load_npz
from hubkern.stripe import StripeKernel

ap = argparse.ArgumentParser()
ap.add_argument("--params", required=True); ap.add_argument("--samples", required=True, help="npz with X (N, 576) int8")
ap.add_argument("--n-eq", type=int, default=64); ap.add_argument("--n-rand", type=int, default=32)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
X = np.load(a.samples)["X"].astype(np.int8)
L = X.shape[1] // 2
eq = X[rng.choice(len(X), a.n_eq, replace=False)]
rnd = np.array([np.concatenate([rng.permutation(x[:L]), rng.permutation(x[L:])]) for x in X[rng.choice(len(X), a.n_rand)]])
x = np.concatenate([eq, rnd]).astype(np.int8)
P = load_npz(a.params)
params = {k: np.asarray(P[k], np.float64) for k in ("z", "w", "u", "back", "back_site", "b4", "b4_site") if k in P}
lp = StripeKernel(P, dtype="double").logpsi(params, x)
np.savez(a.out, x=x, logpsi=lp.astype(np.complex128))
print(len(x), "configs; log|psi| range", lp.real.min(), lp.real.max())
