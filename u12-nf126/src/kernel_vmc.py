"""Fixed-parameter VMC with the shared StripeKernel (qmbl-hubbard PR #6). Params from fort.10 or an SR pickle."""
import os as _os; _H = _os.path.dirname(_os.path.abspath(__file__))
import sys, time, argparse, pickle; sys.path.insert(0, _os.path.join(_H, '..', 'src')); sys.path.insert(0, _os.path.join(_H, '..', '..', 'gpu_kernels'))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from fort10 import read_fort10
from stripe_state import make_params, neighbours
from hubkern.stripe import StripeKernel


def kernel_params(p):
    back = np.asarray(p["back"])
    kp = dict(z=np.asarray(p["Z"]), w=np.asarray(p["V"]), u=np.asarray(p["Vz"]))
    if back.ndim == 2:
        kp["back"] = back
    else:   # (ncls, 2, 4) by Y mod ncls -> back_site (L, 4, 3), b4 (L,)
        L = 288; Y = np.arange(L) % 48; _, shell = neighbours(6, 48)
        bs = back[Y % back.shape[0]]                     # (L, 2, 4)
        kp["back_site"] = np.stack([bs[:, shell, 0], bs[:, shell, 1], bs[:, shell, 2]], -1)
        kp["b4"] = bs[:, 0, 3]
    return kp


def kernel(U=12.0):
    nb, shell = neighbours(6, 48)
    return StripeKernel(dict(L=288, nup=126, nho=162, nb=nb, shell=shell), U=U)


def rand_x(B, rng):
    x = np.zeros((B, 576), np.int8)
    for b in range(B):
        x[b, rng.choice(288, 126, replace=False)] = 1; x[b, 288 + rng.choice(288, 126, replace=False)] = 1
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--fort10', default=_os.path.join(_H, '..', 'fortran', 'fort.10'))
    ap.add_argument('--theta', default=None)
    ap.add_argument('--chains', type=int, default=512); ap.add_argument('--burn', type=int, default=300)
    ap.add_argument('--meas', type=int, default=1000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='kvmc.npz')
    a = ap.parse_args()
    if a.theta:
        import sr
        th = {k: jnp.asarray(v) for k, v in pickle.load(open(a.theta, 'rb'))["theta"].items()}
        p = sr.p_of(th)[0]
    else:
        p = make_params(read_fort10(a.fort10))
    kp = kernel_params(p); K = kernel()
    X = rand_x(a.chains, np.random.default_rng(a.seed)); key = jax.random.PRNGKey(a.seed)
    t0 = time.time()
    for i in range(0, a.burn, 50):
        key, k = jax.random.split(key); X = K.sample(kp, X, 50, k)
        print('burn', i + 50, K.eloc(kp, X).mean(), f'{time.time()-t0:.0f}s', flush=True)
    E = []
    for i in range(a.meas):
        key, k = jax.random.split(key); X = K.sample(kp, X, 1, k); E.append(K.eloc(kp, X))
        if (i + 1) % 100 == 0:
            Ea = np.array(E); nb_ = 20; bm = Ea[: len(Ea) // nb_ * nb_].reshape(nb_, -1).mean(1)
            print(f"meas {i+1} E {Ea.mean():.4f} +- {bm.std(ddof=1)/np.sqrt(nb_):.4f} (20 time blocks) per-site {Ea.mean()/288:.6f} var {Ea.var():.2f} {time.time()-t0:.0f}s", flush=True)
            np.savez(a.out, E=Ea, X=X)
    if E:
        np.savez(a.out, E=np.array(E), X=X)
