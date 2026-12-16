"""Pre-score checks of a host_sr.py state on the GPU (needs the qrec verifier on PYTHONPATH, CuPy, JAX):
python verify_prep.py state.npz inst.json cfg.npz [seed]
1. configurations: StripeKernel Metropolis chains (with site exchanges) + random ones;
   reference log psi from sjb.make_logpsi (JAX dense slogdet, independent of the CUDA code) -> cfg.npz for logpsi-check
2. host_sr log psi vs the JAX reference, and determinism of the cached evaluator (other order, other batch
   companions, a fresh cache, after neighbours were cached)
3. StripeKernel.eloc vs the verifier's generic local energy (its Hamiltonian, host_sr log psi of every connected x')"""
import json, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
from sjb import make_logpsi
from vmc import random_configs, to_x
import host_sr

sp, ip, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
d = np.load(sp)
P = {k: d[k] for k in ("L", "nup", "nho", "nb", "shell")}
for k in ("L", "nup", "nho"):
    P[k] = int(P[k])
params = {k: np.asarray(d[k], np.float64) for k in ("z", "w", "u", "back")}
inst = json.load(open(ip))
nf = int(inst["params"]["Nf"]); L = P["L"]
from hubkern.stripe import StripeKernel
K = StripeKernel(P, U=float(d["U"]))
rng = np.random.default_rng(seed)
t = time.time()
X0 = to_x(*random_configs(rng, 64, L, nf, nf))
Xs = K.sample(params, X0, 300, key=int(rng.integers(1 << 62)), p_exchange=0.25)
X = np.concatenate([Xs[:56], X0[:8]]).astype(np.int8)
print(f"sampled in {time.time()-t:.0f}s, acceptance {K.acceptance:.3f}", flush=True)
assert (X[:, :L].sum(1) == nf).all() and (X[:, L:].sum(1) == nf).all()
lp1 = jax.jit(jax.vmap(make_logpsi(P), in_axes=(None, 0)))
pj = {k: jnp.asarray(v) for k, v in params.items()}
ref = np.asarray(lp1(pj, jnp.asarray(X)))
np.savez(out, x=X, logpsi=ref)


def dev(a, b):
    re = np.max(np.abs(a.real - b.real))
    ph = np.max(np.abs((a.imag - b.imag + np.pi) % (2 * np.pi) - np.pi))
    return max(re, ph)


f = host_sr.build(sp)
r = {}
a = f(X); r["host_vs_jax"] = dev(a, ref)
perm = rng.permutation(len(X)); b = f(X[perm]); r["permuted"] = dev(b, a[perm])
H = __import__("qrec_verify.hamiltonians", fromlist=["build"]).build(inst).hamiltonian
xp, mels = H.get_conn_padded(X[:8])
xp, mels = np.asarray(xp), np.asarray(mels)
nbrs = xp.reshape(-1, 2 * L)
_ = f(nbrs[: 4096])
c = f(np.concatenate([X[::-1], nbrs[4096:6000]]))[: len(X)][::-1]; r["after_neighbours_mixed_batch"] = dev(c, a)
g = host_sr.build(sp); e = np.concatenate([g(X[i:i + 1]) for i in range(len(X))]); r["fresh_cache_one_by_one"] = dev(e, a)
r["direct_StripeKernel.logpsi"] = dev(K.logpsi(params, X), ref)
print("log psi max deviations:", json.dumps(r), flush=True)

n = 32
xp, mels = H.get_conn_padded(X[:n]); xp, mels = np.asarray(xp), np.asarray(mels)
t = time.time()
lpc = np.concatenate([f(xp.reshape(-1, 2 * L)[k:k + 8192]) for k in range(0, n * xp.shape[1], 8192)]).reshape(xp.shape[:-1])
eg = (mels * np.exp(lpc - a[:n, None])).sum(-1)
print(f"generic E_loc of {n} samples ({xp.shape[1]} padded conns each): {time.time()-t:.1f}s", flush=True)
ek = K.eloc(params, X[:n])
ej = []
for k in range(4):
    l = np.asarray(lp1(pj, jnp.asarray(xp[k])))
    ej.append((mels[k] * np.exp(l - ref[k])).sum())
ej = np.array(ej)
print(f"E_loc: max|StripeKernel - generic(host)| = {np.max(np.abs(ek - eg)):.2e}; "
      f"max|generic(host) - generic(JAX)| (4 samples) = {np.max(np.abs(eg[:4] - ej)):.2e}; "
      f"max imag {np.max(np.abs(eg.imag)):.1e}; sample E/site {ek[:56].mean()/L if n > 56 else ek.mean()/L:.4f}")
