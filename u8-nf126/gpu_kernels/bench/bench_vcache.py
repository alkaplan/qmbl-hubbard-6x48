"""Verifier-style Metropolis on the 6x48 record state through CachedLogpsi: 64 chains, nn hop / exchange
proposals, one batched logpsi call per step.  Usage: python bench/bench_vcache.py <stripes dir> [steps]"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
D = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
sys.path.insert(0, D)
import sjb
from hubkern.stripe import StripeKernel
from hubkern.vcache import CachedLogpsi

P = sjb.load_npz(os.path.join(D, "record_6x48_U8_N132.npz"))
S = np.loadtxt(os.path.join(D, "fortran_samples_400.txt.gz"))
X0 = np.stack([sjb.fortran_to_x(c.astype(int), P["nk"]) for c in S[:64, 1:]])
params = sjb.init_params(P)
L, nb = P["L"], P["nb"]
K = StripeKernel(P)
f = CachedLogpsi(K, params)
rng = np.random.default_rng(0)


def propose(x):
    x = x.copy()
    while True:
        i = rng.integers(L); j = nb[i, rng.integers(4)]
        if rng.random() < 0.5:
            o = rng.integers(2) * L
            if x[o + i] != x[o + j]:
                x[o + i], x[o + j] = x[o + j], x[o + i]; return x
        elif x[i] != x[j] and x[L + i] != x[L + j] and x[i] != x[L + i]:
            x[i], x[j] = x[j], x[i]; x[L + i], x[L + j] = x[L + j], x[L + i]; return x


sig = X0.copy(); lsig = f(sig)
props = [np.stack([propose(x) for x in sig]) for _ in range(1)]
t = time.time(); tp = 0.0
nacc = 0
for step in range(steps):
    t1 = time.time(); xp = np.stack([propose(x) for x in sig]); tp += time.time() - t1
    lp = f(xp)
    acc = rng.random(len(sig)) < np.exp(2 * (lp.real - lsig.real))
    sig[acc] = xp[acc]; lsig[acc] = lp[acc]; nacc += acc.sum()
dt = time.time() - t - tp
print(f"{steps} steps x 64 chains: {steps * 64 / dt:.0f} logpsi/s ({dt / steps * 1e3:.2f} ms/call), "
      f"acceptance {nacc / steps / 64:.3f}, stats {f.stats}")
ref = K.logpsi(params, sig)
d = lsig - ref
print("chain logpsi vs scratch: |dRe| max", np.abs(d.real).max(), " rel", np.abs(d.real / ref.real).max(),
      " phase", np.abs(np.exp(1j * d.imag) - 1).max())
