"""SR with StripeKernel sampling, E_loc and CUDA O_k (qmbl-hubbard PR #8), contracted onto sr.py parameters."""
import os as _os; _H = _os.path.dirname(_os.path.abspath(__file__))
import sys, time, argparse, pickle; sys.path.insert(0, _os.path.join(_H, '..', 'src')); sys.path.insert(0, _os.path.join(_H, '..', '..', 'gpu_kernels'))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np, cupy as cp
import sr
from fort10 import read_fort10
from stripe_state import neighbours
from hubkern.stripe import StripeKernel
from kernel_vmc import kernel_params, rand_x

L = sr.L; Y = np.arange(L) % sr.LY
CLS = np.asarray(sr.CLS).astype(np.int32)
_, SHELL = neighbours(sr.LX, sr.LY)


def contract(O, dZ, ncb):
    """Raw kernel O_k pytree (cupy/numpy) -> (B, nparams) in sr.flat order."""
    oz = jax.dlpack.from_dlpack(O["z"]) if isinstance(O["z"], cp.ndarray) else jnp.asarray(O["z"])
    B = oz.shape[0]
    ow = np.asarray(cp.asnumpy(O["w"]) if isinstance(O["w"], cp.ndarray) else O["w"]).reshape(B, -1)
    ou = np.asarray(cp.asnumpy(O["u"]) if isinstance(O["u"], cp.ndarray) else O["u"]).reshape(B, -1)
    bsite = np.asarray(cp.asnumpy(O["back_site"]) if isinstance(O["back_site"], cp.ndarray) else O["back_site"])   # (B,L,4,3)
    b4k = "b4" if "b4" in O else "b4_site"
    b4 = np.asarray(cp.asnumpy(O[b4k]) if isinstance(O[b4k], cp.ndarray) else O[b4k])                               # (B,L)
    ob = np.zeros((B, ncb, 2, 4))
    for c in range(ncb):
        m = (Y % ncb) == c
        for sh in range(2):
            ob[:, c, sh, :3] = bsite[:, m][:, :, SHELL == sh, :].sum((1, 2))
        ob[:, c, 0, 3] = b4[:, m].sum(1)
    oaux = jnp.einsum("kij,bij->bk", dZ.astype(oz.dtype), oz).astype(jnp.float64)
    return jnp.concatenate([jnp.asarray(ow), jnp.asarray(ou), jnp.asarray(ob.reshape(B, -1)), oaux], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default=None)
    ap.add_argument('--chains', type=int, default=512); ap.add_argument('--burn', type=int, default=300)
    ap.add_argument('--nmeas', type=int, default=16); ap.add_argument('--thin', type=int, default=1)
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--lr', type=float, default=0.05); ap.add_argument('--shift', type=float, default=1e-3)
    ap.add_argument('--maxstep', type=float, default=0.05)
    ap.add_argument('--freeze', default='')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default='srok.pkl')
    a = ap.parse_args()
    th = sr.theta_from_fortran(read_fort10(_os.path.join(_H, '..', 'fortran', 'fort.10')))
    X = None
    if a.init:
        d = pickle.load(open(a.init, 'rb')); th = {k: jnp.asarray(v) for k, v in d["theta"].items()}; X = d.get("X")
    ncb = th["back"].shape[0]
    mask = jnp.concatenate([jnp.full(th[k].size, 0.0 if k in a.freeze.split(',') else 1.0) for k in ("jd", "jz", "back", "aux")])
    nb, shell = neighbours(sr.LX, sr.LY)
    K = StripeKernel(dict(L=L, nup=sr.NU, nho=L - sr.ND, nb=nb, shell=shell), U=sr.U)
    if X is None or X.shape[0] != a.chains:
        X = rand_x(a.chains, np.random.default_rng(a.seed))
    key = jax.random.PRNGKey(a.seed)
    p, e, v = sr.p_of(th); kp = kernel_params(p)
    t0 = time.time()
    if a.check:
        X = K.sample(kp, X[:16], 20, key)
        dZ = sr.dZ_basis(e, v)
        O1 = contract(K.ok(kp, X, ok_dtype="double", wcls=CLS, ucls=CLS), dZ, ncb)
        O2 = sr.O_batch(th, p["Z"], dZ, jnp.asarray(X))
        O1 = O1 - O1.mean(0); O2 = O2 - O2.mean(0)
        names = ["jd"] * th["jd"].size + ["jz"] * th["jz"].size + ["back"] * th["back"].size + ["aux"] * th["aux"].size
        for g in ("jd", "jz", "back", "aux"):
            idx = np.array([n == g for n in names])
            print(g, 'max |dO|', float(jnp.abs(O1[:, idx] - O2[:, idx]).max()), 'scale', float(jnp.abs(O2[:, idx]).max()))
        return
    for i in range(0, a.burn, 50):
        key, k = jax.random.split(key); X = K.sample(kp, X, 50, k)
        print('burn', i + 50, K.eloc(kp, X).mean(), f'{time.time()-t0:.0f}s', flush=True)
    hist = []
    for itr in range(a.iters):
        p, e, v = sr.p_of(th); kp = kernel_params(p); dZ = sr.dZ_basis(e, v)
        Os = []
        key, k = jax.random.split(key)
        traj = K.sample(kp, X, 0, k, n_samples=a.nmeas, thin=a.thin,
                        on_sample=lambda i, O: Os.append(contract(O, dZ, ncb)), ok_kw=dict(wcls=CLS, ucls=CLS))
        X = traj[-1]
        E = jnp.asarray(np.concatenate([K.eloc(kp, traj[i]) for i in range(a.nmeas)]))
        O = jnp.concatenate(Os) * mask[None]
        N = E.shape[0]; Em = E.mean(); Oc = O - O.mean(0)
        g = 2 * Oc.T @ (E - Em) / N
        S = Oc.T @ Oc / N
        Sreg = S + jnp.diag(a.shift * jnp.diag(S) + 1e-6 * mask + (1 - mask))
        dth = -a.lr * jnp.linalg.solve(Sreg, g)
        nrm = float(jnp.sqrt(dth @ S @ dth))
        if nrm > a.maxstep:
            dth = dth * a.maxstep / nrm
        th = sr.unflat(th, sr.flat(th) + dth * mask)
        gap = float(e[sr.NEL] - e[sr.NEL - 1])
        err = float(E.reshape(a.nmeas, -1).mean(1).std(ddof=1) / np.sqrt(a.nmeas))
        hist.append((float(Em), err, float(E.var())))
        print(f"it {itr} E {float(Em):.4f} +- {err:.4f} var {float(E.var()):.2f} step {nrm:.3g} gap {gap:.4f} {time.time()-t0:.0f}s", flush=True)
        if itr % 5 == 0 or itr == a.iters - 1:
            pickle.dump({"theta": {k_: np.asarray(v_) for k_, v_ in th.items()}, "hist": hist, "names": sr.NAMES, "X": X}, open(a.out, 'wb'))


if __name__ == "__main__":
    main()
