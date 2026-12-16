"""logpsi-check configurations for the one-Lanczos-step state psi_LS = psi (1 + alpha E_loc) (needs the verifier on
PYTHONPATH, JAX, CuPy, hubkern on $QMBL_HUBKERN):  python verify_ls_prep.py state.npz inst.json cfg.npz [seed]
Reference, independent of the CUDA code: log psi from sjb.make_logpsi (JAX dense) and E_loc = sum_x' H_xx' psi(x')/psi(x)
over the verifier's own Hamiltonian connections, every psi(x') also from JAX; log psi_LS = log psi + log(1 + alpha E_loc)
(complex log: + i pi where 1 + alpha E_loc < 0). Configurations: StripeKernel chains of psi with site exchanges + random."""
import json, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sjb import make_logpsi
from vmc import random_configs, to_x
sys.path.insert(0, os.environ["QMBL_HUBKERN"])
from hubkern.stripe import StripeKernel
from qrec_verify.hamiltonians import build as build_h

sp, ip, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
d = np.load(sp)
P = {k: d[k] for k in ("L", "nup", "nho", "nb", "shell")}
for k in ("L", "nup", "nho"):
    P[k] = int(P[k])
params = {k: np.asarray(d[k], np.float64) for k in ("z", "w", "u", "back")}
alpha, L = float(d["alpha"]), P["L"]
inst = json.load(open(ip)); nf = int(inst["params"]["Nf"])
rng = np.random.default_rng(seed)
K = StripeKernel(P, U=float(d["U"]))
X0 = to_x(*random_configs(rng, 48, L, nf, nf))
Xs = K.sample(params, X0, 300, key=int(rng.integers(1 << 62)), p_exchange=0.25)
X = np.concatenate([Xs[:40], X0[:8]]).astype(np.int8)
assert (X[:, :L].sum(1) == nf).all() and (X[:, L:].sum(1) == nf).all()
lp1 = jax.jit(jax.vmap(make_logpsi(P), in_axes=(None, 0)))
pj = {k: jnp.asarray(v) for k, v in params.items()}
lpj = lambda Y: np.concatenate([np.asarray(lp1(pj, jnp.asarray(Y[i:i + 512]))) for i in range(0, len(Y), 512)])
t = time.time()
ref0 = lpj(X)
xp, mels = build_h(inst).hamiltonian.get_conn_padded(X)
xp, mels = np.asarray(xp), np.asarray(mels)
lpc = lpj(xp.reshape(-1, 2 * L)).reshape(xp.shape[:-1])
e = (mels * np.exp(lpc - ref0[:, None])).sum(-1)
ref = ref0 + np.log((1 + alpha * e).astype(np.complex128))
print(f"JAX reference for {len(X)} configs ({xp.shape[1]} padded conns each) in {time.time()-t:.0f}s; alpha={alpha}; "
      f"E_loc/site mean {e.real.mean()/L:.4f}, max imag {np.abs(e.imag).max():.1e}; "
      f"1+alpha E_loc in [{(1+alpha*e.real).min():.3f}, {(1+alpha*e.real).max():.3f}]", flush=True)
np.savez(out, x=X, logpsi=ref)
