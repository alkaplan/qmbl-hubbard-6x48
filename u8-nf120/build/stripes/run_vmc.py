"""VMC energy of the record state (and, with --alpha, of the Lanczos-step state by reweighting is NOT done here):
PYTHONPATH=<verifier> python run_vmc.py npz NF n_chains n_sweeps out.npz"""
import sys, time, numpy as np, jax, jax.numpy as jnp
from sjb import load_npz, init_params
from fastel import make_fast
from vmc import make_sampler, random_configs, to_x
from qrec_verify.hamiltonians import square_bonds
P = load_npz(sys.argv[1]); nf = int(sys.argv[2]); nc = int(sys.argv[3]); ns = int(sys.argv[4]); out = sys.argv[5]
bonds = square_bonds(6, 48, ("P", "P"))[0]
params = init_params(P)
sweep = make_sampler(P, bonds)
_, eloc, _ = make_fast(P, bonds, 8.0)
eloc = jax.jit(eloc)
rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 0)
up, dn = random_configs(rng, nc, 288, nf, nf)
key = jax.random.PRNGKey(rng.integers(1 << 30))
E, X = [], []
t0 = time.time()
for it in range(ns):
    key, sub = jax.random.split(key)
    up, dn, acc = sweep(params, jnp.asarray(up), jnp.asarray(dn), jax.random.split(sub, nc))
    x = to_x(np.asarray(up), np.asarray(dn))
    e = np.asarray(eloc(params, x)) / 288
    E.append(e); X.append(x)
    if it % 10 == 0:
        Ea = np.array(E)
        print(it, f"{time.time()-t0:.0f}s acc {float(np.mean(acc)):.3f} E/site now {e.mean():.5f} "
              f"run(after 20) {Ea[20:].mean() if len(Ea) > 20 else float('nan'):.5f}", flush=True)
        np.savez(out, E=np.array(E), X=np.array(X[-1]))
np.savez(out, E=np.array(E), X=np.array(X[-1]), Xall=np.array(X[-200:]))
