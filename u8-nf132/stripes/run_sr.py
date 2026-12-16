"""SR optimisation of the generalised stripe state on the shared GPU kernel (hubkern.stripe, PR #6)."""
import argparse, os, sys, time, pickle, numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # leave the GPU to CuPy (StripeKernel)
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from sjb import load_npz, init_params, fortran_to_x
from opt import theta_from_record, expand, make_sr, make_sr_gpu
from hubkern.stripe import StripeKernel

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--resume")
ap.add_argument("--chains", type=int, default=1024); ap.add_argument("--per_chain", type=int, default=2)
ap.add_argument("--thin", type=int, default=2); ap.add_argument("--burn", type=int, default=200)
ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--lr", type=float, default=0.01)
ap.add_argument("--shift", type=float, default=1e-2); ap.add_argument("--px", type=float, default=0.25); ap.add_argument("--eval_samples", type=int, default=0)
ap.add_argument("--jax_grads", action="store_true", help="JAX per-sample gradients instead of the CUDA O_k")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
P = load_npz(os.path.join(here, "record_6x48_U8_N132.npz"))
th = theta_from_record(P, init_params(P))
X, it0 = None, 0
if a.resume:
    d = pickle.load(open(a.resume, "rb")); th, X, it0 = d["theta"], d["X"], d["it"] + 1
    X = X[np.arange(a.chains) % len(X)]
K = StripeKernel(P)
np_ = lambda p: {k: np.asarray(v) for k, v in p.items()}
if X is None:
    S = np.loadtxt(os.path.join(here, "fortran_samples_400.txt.gz"))
    X0 = np.stack([fortran_to_x(c, P["nk"]) for c in S[:, 1:].astype(int)])
    X = X0[np.arange(a.chains) % len(X0)]
t = time.time(); X = K.sample(np_(expand(th)), X, a.burn, key=0, p_exchange=a.px); print(f"burn {a.burn} sweeps {time.time()-t:.0f}s acc {K.acceptance:.3f}", flush=True)
if a.eval_samples:
    T = K.sample(np_(expand(th)), X, 0, key=1, n_samples=a.eval_samples, thin=a.thin, p_exchange=a.px)
    E = np.stack([K.eloc(np_(expand(th)), T[i]) for i in range(len(T))])   # (n, chains)
    cm = E.mean(0); print(f"eval: E = {E.mean():.4f} +- {cm.std()/np.sqrt(len(cm)):.4f}  ({E.mean()/288:.6f}/site), var {E.var():.2f}", flush=True)
    sys.exit()
def sample(p, X, key):
    T = K.sample(np_(p), X, a.thin, key=key, n_samples=a.per_chain, thin=a.thin, p_exchange=a.px)
    return T.reshape(-1, T.shape[-1])
step = make_sr_gpu(K, sample, diag_shift=a.shift, lr=a.lr) if not a.jax_grads else make_sr(P, lambda p, X: K.eloc(np_(p), X), sample, diag_shift=a.shift, lr=a.lr, chunk=128,
               before_grads=lambda: __import__('cupy').get_default_memory_pool().free_all_blocks())
for it in range(it0, it0 + a.steps):
    t = time.time()
    th, Xs, info = step(th, X, it + 1)
    X = Xs.reshape(a.per_chain, -1, Xs.shape[-1])[-1]           # each chain's last state
    print(f"{it} E {info['E']:.3f} err {info['err']:.3f} var {info['var']:.2f} |dx| {info['dx']:.3g} acc {K.acceptance:.3f} {time.time()-t:.1f}s", flush=True)
    if it % 20 == 19 or it == it0 + a.steps - 1:
        pickle.dump(dict(theta=jax.tree.map(np.asarray, th), X=X, it=it), open(a.out + ".tmp", "wb")); os.replace(a.out + ".tmp", a.out)
