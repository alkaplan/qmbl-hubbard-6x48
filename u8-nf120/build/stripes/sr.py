"""Stochastic reconfiguration (minSR form) for an extended stripe ansatz: free orbitals z (2L x N), stripe-periodic
Jastrows (one row of 2-body couplings per site class x mod `period`, any displacement), backflow `back`.
python sr.py npz NF out_prefix [n_samples n_steps tau]"""
import os, sys, time, numpy as np, jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from sjb import load_npz, init_params, make_logpsi
from vmc import random_configs, to_x

jax.config.update("jax_enable_x64", True)


def displacement_table(L, lx=6, ly=48):
    X, Y = np.arange(L) // ly, np.arange(L) % ly
    dx = (X[None, :] - X[:, None]) % lx
    dy = (Y[None, :] - Y[:, None]) % ly
    return dx * ly + dy, Y          # D[i, j] in [0, L); Y = coordinate along the 48 direction


def make_ext(P, period=12, lx=6, ly=48):
    L = P["L"]
    D, Y = displacement_table(L, lx, ly)
    cls = Y % period
    Dj, cj = jnp.asarray(D), jnp.asarray(cls)

    def to_table(m):
        T = np.zeros((period, L))
        T[cls[:, None].repeat(L, 1), D] = m       # translation-invariant m: consistent
        return T

    def full(T):
        a = T[cj[:, None], Dj]
        return 0.5 * (a + a.T)

    def init(P):
        return {"z": jnp.asarray(P["z"]), "Jw": jnp.asarray(to_table(P["w"])), "Ju": jnp.asarray(to_table(P["u"])),
                "back": jnp.asarray(P["back"])}

    def to_sjb(e):
        return {"z": e["z"], "w": full(e["Jw"]), "u": full(e["Ju"]), "back": e["back"]}
    return init, to_sjb


def main():
    P = load_npz(sys.argv[1]); nf = int(sys.argv[2]); out = sys.argv[3]
    ns = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
    nsteps = int(sys.argv[5]) if len(sys.argv) > 5 else 100
    tau = float(sys.argv[6]) if len(sys.argv) > 6 else 0.02
    from qrec_verify.hamiltonians import square_bonds
    bonds = square_bonds(6, 48, ("P", "P"))[0]
    init, to_sjb = make_ext(P)
    e = init(P)
    if os.environ.get("INIT"):
        Q = np.load(os.environ["INIT"]); e = {k: jnp.asarray(Q[k]) for k in e}
    lp1 = make_logpsi(P)
    flat0, unravel = ravel_pytree(e)
    print("n_params", flat0.size, flush=True)

    @jax.jit
    def grads(e, X):
        f = lambda ee, x: jnp.real(lp1(to_sjb(ee), x))
        g = jax.vmap(jax.grad(f), in_axes=(None, 0))(e, X)
        return jax.vmap(lambda gg: ravel_pytree(gg)[0])(g)

    sys.path.insert(0, os.environ.get("HUBKERN", "../gpu_kernels"))
    from hubkern.stripe import StripeKernel
    import cupy as cp
    K = StripeKernel(P)
    nc = 256
    rng = np.random.default_rng(int(os.environ.get("SEED", "0")))
    X = to_x(*random_configs(rng, nc, 288, nf, nf))
    X = K.sample(to_sjb(e), X, int(os.environ.get("BURN", "400")), key=rng.integers(1 << 62))
    hist = []
    for it in range(nsteps):
        t0 = time.time()
        p = to_sjb(e)
        traj = K.sample(p, X, 2, key=rng.integers(1 << 62), n_samples=ns // nc, thin=2)
        X = traj[-1]
        Xs = traj.reshape(-1, 576)
        t1 = time.time()
        El = np.concatenate([K.eloc(p, Xs[i:i + nc]) for i in range(0, len(Xs), nc)])
        cp.get_default_memory_pool().free_all_blocks()
        O = [grads(e, jnp.asarray(Xs[i:i + 64])).astype(jnp.float32) for i in range(0, len(Xs), 64)]
        O = jnp.concatenate(O)
        t2 = time.time()
        Em = El.mean()
        eps = jnp.asarray((El - Em) / np.sqrt(ns))
        m = O.mean(0)
        v = O @ m
        OOt = sum(jnp.dot(O[:, c:c + 16384], O[:, c:c + 16384].T, preferred_element_type=jnp.float32)
                  for c in range(0, O.shape[1], 16384)).astype(jnp.float64)
        T = (OOt - v[:, None] - v[None, :] + m @ m) / ns
        lam = 1e-4 * jnp.trace(T) / ns + 1e-8
        y = jnp.linalg.solve(T + lam * jnp.eye(ns), eps).astype(jnp.float32)
        dth = -tau * ((y @ O - m * y.sum()) / np.float32(np.sqrt(ns))).astype(jnp.float64)
        del O
        flat, _ = ravel_pytree(e)
        e = unravel(flat + dth)
        hist.append((Em / 288, El.std() / 288 / np.sqrt(ns), El.var()))
        print(f"{it} E/site {Em/288:.5f} +- {El.std()/288/np.sqrt(ns):.5f} var {El.var():.2f} "
              f"|d| {float(jnp.linalg.norm(dth)):.3e} t {t1-t0:.0f}+{t2-t1:.0f}+{time.time()-t2:.0f}s", flush=True)
        if it % 10 == 9 or it == nsteps - 1:
            np.savez(out + "_params.npz", **{k: np.asarray(v) for k, v in e.items()}, hist=np.array(hist))


if __name__ == "__main__":
    main()
