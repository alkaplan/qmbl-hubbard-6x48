"""SR optimisation of the generalised stripe Jastrow + backflow state (6x48 U=12 Nf=126 by default)."""
import os as _os; _H = _os.path.dirname(_os.path.abspath(__file__))
import sys, time, argparse, pickle; sys.path.insert(0, _os.path.join(_H, '..', 'src'))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from fort10 import read_fort10
from stripe_state import build
from fastvmc import FastVMC
from aux_h import stripe_basis, fortran_to_basis

LX, LY, NU, ND, U = 6, 48, 126, 126, 12.0
L = LX * LY; NEL = NU + L - ND
i = np.arange(L); X, Y = i // LY, i % LY
dX = np.abs(X[:, None] - X[None]); dX = np.minimum(dX, LX - dX)
dY = np.abs(Y[:, None] - Y[None]); dY = np.minimum(dY, LY - dY)
CLS = jnp.asarray(dX * (LY // 2 + 1) + dY)
NCLS = (LX // 2 + 1) * (LY // 2 + 1)
NAMES, MATS = stripe_basis(LX, LY)
MATS = jnp.asarray(np.array(MATS))


def theta_from_fortran(f10, ncls_back=6):
    V, Vz = np.log(f10["v"]), np.log(f10["vsz"])
    C = np.asarray(CLS)
    jd = np.array([V[C == k][0] for k in range(NCLS)]); jz = np.array([Vz[C == k][0] for k in range(NCLS)])
    back = np.tile(f10["back"][:2, :4][None], (ncls_back, 1, 1))
    aux = fortran_to_basis(NAMES, f10["dd"][:2], f10["dek"][:2], f10["dup"][0], f10["muf"])
    return {k: jnp.asarray(v) for k, v in dict(jd=jd, jz=jz, back=back, aux=aux).items()}


def orbitals(aux):
    H = jnp.einsum("k,kij->ij", aux, MATS)
    e, v = jnp.linalg.eigh(H)
    return e, v


def p_of(th):
    e, v = orbitals(th["aux"])
    return {"V": th["jd"][CLS], "Vz": th["jz"][CLS], "Z": v[:, :NEL], "back": th["back"]}, e, v


def dZ_basis(e, v):
    Zo, Zu = v[:, :NEL], v[:, NEL:]
    F = 1.0 / (e[:NEL][None, :] - e[NEL:][:, None])           # (nun, nocc)
    Xk = jnp.einsum("ia,kij,jb->kab", Zu, MATS, Zo)
    return jnp.einsum("ia,kab->kib", Zu, Xk * F[None])


logpsi_b = build(LX, LY, NU, ND)


def f_sample(jd, jz, back, Z, x):
    p = {"V": jd[CLS], "Vz": jz[CLS], "Z": Z, "back": back}
    return logpsi_b(p, x[None])[0].real


grad_s = jax.grad(f_sample, argnums=(0, 1, 2, 3))


@jax.jit
def O_batch(th, Z, dZ, x):
    def one(xx):
        gjd, gjz, gb, gZ = grad_s(th["jd"], th["jz"], th["back"], Z, xx)
        return jnp.concatenate([gjd, gjz, gb.ravel(), jnp.einsum("kij,ij->k", dZ, gZ)])
    return jax.lax.map(one, x, batch_size=16)


def flat(th):
    return jnp.concatenate([th["jd"], th["jz"], th["back"].ravel(), th["aux"]])


def unflat(th, v):
    o = 0; out = {}
    for k in ("jd", "jz", "back", "aux"):
        n = th[k].size; out[k] = v[o:o + n].reshape(th[k].shape); o += n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fort10', default=_os.path.join(_H, '..', 'fortran', 'fort.10'))
    ap.add_argument('--init', default=None)
    ap.add_argument('--chains', type=int, default=256); ap.add_argument('--burn', type=int, default=60)
    ap.add_argument('--sweeps', type=int, default=8); ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.05); ap.add_argument('--shift', type=float, default=1e-3)
    ap.add_argument('--maxstep', type=float, default=0.05)
    ap.add_argument('--freeze', default='', help='comma list of groups to keep fixed: jd,jz,back,aux')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default='sr_theta.pkl')
    a = ap.parse_args()
    th = theta_from_fortran(read_fort10(a.fort10))
    if a.init:
        th = {k: jnp.asarray(v) for k, v in pickle.load(open(a.init, 'rb'))["theta"].items()}
    mask = jnp.concatenate([jnp.full(th[k].size, 0.0 if k in a.freeze.split(',') else 1.0) for k in ("jd", "jz", "back", "aux")])
    F = FastVMC(LX, LY, NU, ND, U)
    B = a.chains
    rng = np.random.default_rng(a.seed)
    x = np.zeros((B, 2 * L), np.int8)
    for b in range(B):
        x[b, rng.choice(L, ND, replace=False)] = 1; x[b, L + rng.choice(L, NU, replace=False)] = 1
    init = jax.jit(jax.vmap(F.init_one, in_axes=(None, 0)))
    refresh = jax.jit(jax.vmap(F.refresh_one, in_axes=(None, 0)))
    eloc = jax.jit(jax.vmap(F.eloc_one, in_axes=(None, 0)))
    f32 = lambda t: jax.tree.map(lambda z: z.astype(jnp.float32) if z.dtype == jnp.float64 else z, t)

    @jax.jit
    def sweep(p, st, key):
        p32, st32 = f32(p), f32(st)
        def body(s, k):
            s, acc = jax.vmap(F.step_one, in_axes=(None, 0, 0))(p32, s, jax.random.split(k, B))
            return s, acc.mean()
        st32, acc = jax.lax.scan(body, st32, jax.random.split(key, L))
        return jax.tree.map(lambda n, o: n.astype(o.dtype), st32, st), acc.mean()

    p, e, v = p_of(th)
    st = init(p, jnp.asarray(x)); key = jax.random.PRNGKey(a.seed)
    t0 = time.time()
    for it in range(a.burn):
        key, k = jax.random.split(key); st, acc = sweep(p, st, k); st = refresh(p, st)
        if it % 20 == 0:
            print('burn', it, float(acc), float(eloc(p, st).mean()), f'{time.time()-t0:.0f}s', flush=True)
    hist = []
    for itr in range(a.iters):
        p, e, v = p_of(th)
        dZ = dZ_basis(e, v)
        st = refresh(p, st)
        Es, Os = [], []
        for sw in range(a.sweeps):
            key, k = jax.random.split(key); st, acc = sweep(p, st, k); st = refresh(p, st)
            Es.append(eloc(p, st)); Os.append(O_batch(th, p["Z"], dZ, F.x_of(st) if False else jax.vmap(F.x_of)(st)))
        E = jnp.concatenate(Es); O = jnp.concatenate(Os) * mask[None]
        N = E.shape[0]
        Em = E.mean(); Oc = O - O.mean(0)
        g = 2 * Oc.T @ (E - Em) / N
        S = Oc.T @ Oc / N
        Sd = jnp.diag(S)
        Sreg = S + jnp.diag(a.shift * Sd + 1e-6 * mask + (1 - mask))
        d = -a.lr * jnp.linalg.solve(Sreg, g)
        nrm = float(jnp.sqrt(d @ S @ d))
        if nrm > a.maxstep:
            d = d * a.maxstep / nrm
        th = unflat(th, flat(th) + d * mask)
        gap = float(e[NEL] - e[NEL - 1])
        err = float(E.reshape(a.sweeps, -1).mean(1).std() / np.sqrt(a.sweeps))
        hist.append((float(Em), err, float(E.var())))
        print(f"it {itr} E {float(Em):.4f} +- {err:.4f} var {float(E.var()):.2f} acc {float(acc):.3f} step {nrm:.3g} gap {gap:.4f} {time.time()-t0:.0f}s", flush=True)
        if itr % 5 == 0 or itr == a.iters - 1:
            pickle.dump({"theta": {k: np.asarray(v_) for k, v_ in th.items()}, "hist": hist, "names": NAMES}, open(a.out, 'wb'))


if __name__ == "__main__":
    main()
