"""VMC energy with blocking errors (per-chain series, binned): python measure.py npz NF n_per_chain [sr_params.npz]
env: CHAINS (256), THIN (4 sweeps), BURN (400), SEED."""
import os, sys, numpy as np
sys.path.insert(0, os.environ.get("HUBKERN", "../gpu_kernels"))
from hubkern.stripe import StripeKernel
from sjb import load_npz, init_params
from vmc import random_configs, to_x

P = load_npz(sys.argv[1]); nf = int(sys.argv[2]); n = int(sys.argv[3])
params = {k: np.asarray(v) for k, v in init_params(P).items()}
if len(sys.argv) > 4:
    import jax.numpy as jnp
    from sr import make_ext
    _, to_sjb = make_ext(P)
    Q = np.load(sys.argv[4])
    params = {k: np.asarray(v) for k, v in to_sjb({k: jnp.asarray(Q[k]) for k in ("z", "Jw", "Ju", "back")}).items()}
nc = int(os.environ.get("CHAINS", "256")); thin = int(os.environ.get("THIN", "4"))
rng = np.random.default_rng(int(os.environ.get("SEED", "7")))
K = StripeKernel(P)
X = K.sample(params, to_x(*random_configs(rng, nc, 288, nf, nf)), int(os.environ.get("BURN", "400")),
             key=rng.integers(1 << 62))
E = []
for blk in range(0, n, 64):
    traj = K.sample(params, X, thin, key=rng.integers(1 << 62), n_samples=min(64, n - blk), thin=thin)
    X = traj[-1]
    E.append(np.stack([K.eloc(params, t) for t in traj]))
E = np.concatenate(E) / 288                     # (n, nc)
for b in (8, 32, 128):
    if len(E) // b >= 4:
        m = E[: len(E) // b * b].reshape(-1, b, nc).mean(1)
        print(f"bin {b} sweeps x{thin}: err {m.std() / np.sqrt(m.size):.6f}")
print(f"E/site {E.mean():.6f} var {E.var() * 288 * 288:.2f} N {E.size} acc {K.acceptance:.3f}")
