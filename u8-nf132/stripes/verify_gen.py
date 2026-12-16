"""Pre-score checks of a host_gen.py state (needs the qrec verifier on PYTHONPATH, CuPy, JAX):
python verify_gen.py state.npz inst.json cfg.npz [seed]
1. configurations: StripeKernel chains (with site exchanges) + random ones; reference log psi from sjb.make_logpsi
   (JAX dense slogdet, independent of the CUDA code) -> cfg.npz for `op_verify.py logpsi-check`
2. host_gen log psi vs the JAX reference; determinism of the cached evaluator (permuted, mixed batches, fresh cache)
3. StripeKernel.eloc vs the verifier's generic local energy (its Hamiltonian, host_gen log psi of every connected x')"""
import json, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sjb import make_logpsi
import host_gen

sp, ip, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
P, params, U = host_gen.load_state(sp)
inst = json.load(open(ip))
nf, L = int(inst["params"]["Nf"]), P["L"]
assert float(inst["params"]["U"]) == U and inst["n_sites"] == L
host_gen.kernel_path()
from hubkern.stripe import StripeKernel
K = StripeKernel(P, U=U)
rng = np.random.default_rng(seed)
X0 = np.zeros((64, 2 * L), np.int8)
for k in range(64):
    X0[k, rng.choice(L, nf, replace=False)] = 1
    X0[k, L + rng.choice(L, nf, replace=False)] = 1
t = time.time()
Xs = K.sample(params, X0, 300, key=int(rng.integers(1 << 62)), p_exchange=0.25)
X = np.concatenate([Xs[:56], X0[:8]]).astype(np.int8)
print(f"sampled in {time.time()-t:.0f}s, acceptance {K.acceptance:.3f}", flush=True)
assert (X[:, :L].sum(1) == nf).all() and (X[:, L:].sum(1) == nf).all()
lp1 = jax.jit(jax.vmap(make_logpsi(P), in_axes=(None, 0)))
pj = {k: jnp.asarray(v) for k, v in params.items() if k != "back" or "back_site" not in params}
ref = np.asarray(lp1(pj, jnp.asarray(X)))
np.savez(out, x=X, logpsi=ref)


def dev(a, b):
    return max(np.max(np.abs(a.real - b.real)), np.max(np.abs((a.imag - b.imag + np.pi) % (2 * np.pi) - np.pi)))


f = host_gen.build(sp)
r = {}
a = f(X); r["host_vs_jax"] = dev(a, ref)
perm = rng.permutation(len(X)); r["permuted"] = dev(f(X[perm]), a[perm])
H = __import__("qrec_verify.hamiltonians", fromlist=["build"]).build(inst).hamiltonian
xp, mels = H.get_conn_padded(X[:8])
nbrs = np.asarray(xp).reshape(-1, 2 * L)
_ = f(nbrs[:4096])
c = f(np.concatenate([X[::-1], nbrs[4096:6000]]))[:len(X)][::-1]; r["after_neighbours_mixed_batch"] = dev(c, a)
g = host_gen.build(sp); r["fresh_cache_one_by_one"] = dev(np.concatenate([g(X[i:i + 1]) for i in range(len(X))]), a)
r["direct_StripeKernel.logpsi"] = dev(K.logpsi(params, X), ref)
print("log psi max deviations:", json.dumps(r), flush=True)

n = 32
xp, mels = H.get_conn_padded(X[:n]); xp, mels = np.asarray(xp), np.asarray(mels)
t = time.time()
lpc = np.concatenate([f(xp.reshape(-1, 2 * L)[k:k + 8192])
                      for k in range(0, n * xp.shape[1], 8192)]).reshape(xp.shape[:-1])
eg = (mels * np.exp(lpc - a[:n, None])).sum(-1)
print(f"generic E_loc of {n} samples: {time.time()-t:.1f}s", flush=True)
ek = K.eloc(params, X[:n])
ej = np.array([(mels[k] * np.exp(np.asarray(lp1(pj, jnp.asarray(xp[k]))) - ref[k])).sum() for k in range(4)])
print(f"E_loc: max|StripeKernel - generic(host)| = {np.max(np.abs(ek - eg)):.2e}; "
      f"max|generic(host) - generic(JAX)| (4 samples) = {np.max(np.abs(eg[:4] - ej)):.2e}; "
      f"max imag {np.max(np.abs(eg.imag)):.1e}; sampled E/site {ek[:min(n, 56)].mean()/L:.4f}")
ok = r["host_vs_jax"] < 1e-8 and max(r.values()) < 1e-8 and np.max(np.abs(ek - eg)) < 1e-8
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
