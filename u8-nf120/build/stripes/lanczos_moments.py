"""Energy of the one-Lanczos-step state (1 + a H)|psi> from moments of psi:
E(a) = (h1 + 2a h2 + a^2 h3) / (1 + 2a h1 + a^2 h2), h_k = <H^k>_psi, with
h3 = <E_L(x) sum_x' H_xx' psi(x')/psi(x) E_L(x')>. Uses StripeKernel for sampling, E_loc and log psi.
python lanczos_moments.py npz NF n_samples [params.npz from sr.py]"""
import os, sys, numpy as np
sys.path.insert(0, os.environ.get("HUBKERN", "../gpu_kernels"))
from hubkern.stripe import StripeKernel
from sjb import load_npz, init_params
from vmc import random_configs, to_x
from qrec_verify.hamiltonians import hubbard

P = load_npz(sys.argv[1]); nf = int(sys.argv[2]); ns = int(sys.argv[3])
params = init_params(P)
if len(sys.argv) > 4:
    import jax.numpy as jnp
    from sr import make_ext
    _, to_sjb = make_ext(P)
    Q = np.load(sys.argv[4]); params = {k: np.asarray(v) for k, v in to_sjb({k: jnp.asarray(Q[k]) for k in ("z", "Jw", "Ju", "back")}).items()}
params = {k: np.asarray(v) for k, v in params.items()}
_, H, _ = hubbard(6, 48, nf, nf, 8.0)
K = StripeKernel(P); K2 = StripeKernel(P)
rng = np.random.default_rng(int(os.environ.get("SEED", "1")))
nc = 128
X = to_x(*random_configs(rng, nc, 288, nf, nf))
X = K.sample(params, X, 300, key=rng.integers(1 << 62))
traj = K.sample(params, X, 4, key=rng.integers(1 << 62), n_samples=ns // nc, thin=4).reshape(-1, 576)
E1, T3 = [], []
for k, x in enumerate(traj):
    xp, mel = H.get_conn_padded(x)
    xp, mel = np.asarray(xp), np.asarray(mel)
    xa = np.concatenate([x[None], xp])
    lp = np.concatenate([K2.logpsi(params, xa[i:i + 128]) for i in range(0, len(xa), 128)])
    el = np.concatenate([K2.eloc(params, xa[i:i + 128]) for i in range(0, len(xa), 128)])
    r = np.real(np.exp(lp[1:] - lp[0]))
    E1.append(el[0]); T3.append(el[0] * np.sum(mel * r * el[1:]))
    if k % 500 == 499:
        print(k + 1, flush=True)
E1, T3 = np.array(E1), np.array(T3)
h1, h2, h3 = E1.mean(), (E1 ** 2).mean(), T3.mean()
a = np.linspace(-0.05, 0.05, 2001)
Ea = (h1 + 2 * a * h2 + a * a * h3) / (1 + 2 * a * h1 + a * a * h2)
i = np.argmin(Ea)
# jackknife error on E(a*) - E(0)
nb = 20; idx = np.array_split(np.arange(len(E1)), nb); d = []
for b in idx:
    m = np.ones(len(E1), bool); m[b] = False
    g1, g2, g3 = E1[m].mean(), (E1[m] ** 2).mean(), T3[m].mean()
    E = (g1 + 2 * a * g2 + a * a * g3) / (1 + 2 * a * g1 + a * a * g2)
    d.append(E.min() - g1)
d = np.array(d); err = np.sqrt((nb - 1) * d.var())
print(f"N={len(E1)} E0/site {h1/288:.5f} var {h2-h1**2:.2f}  a*={a[i]:.4f} E(a*)/site {Ea[i]/288:.5f} "
      f"gain/site {(Ea[i]-h1)/288:.5f} +- {err/288:.5f}")
