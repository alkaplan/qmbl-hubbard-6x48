"""Reference log psi for `op_verify.py logpsi-check` of a per-site-backflow npz (back_site, b4), in pure JAX
(stripes/sjb.py of qmbl-hubbard generalised from shell to per-site backflow), independent of the CUDA StripeKernel.
usage: python mkcfg_site.py <params.npz> <configs.npz with x> <out.npz>"""
import sys, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)


def make_logpsi(P):
    L, nup, nho = int(P["L"]), int(P["nup"]), int(P["nho"])
    nb = jnp.asarray(P["nb"]); sites = jnp.arange(L)

    def logpsi(p, x):
        z, w, u, bs, b4 = p["z"], p["w"], p["u"], p["back_site"], p["b4"]
        zu, zh = z[:L], z[L:]
        x = x.astype(jnp.float64)
        ndn, up = x[:L], x[L:]; hole = 1 - ndn
        dbl, emp, sd = up * ndn, hole * (1 - up), (1 - up) * ndn
        q = up - hole; s = up + hole - 1
        lj = 0.5 * q @ w @ q + 0.5 * s @ u @ s
        iu = jnp.nonzero(up, size=nup)[0]; ih = jnp.nonzero(hole, size=nho)[0]

        def rows(idx, zz, is_a, a1, a3, bb2, bb3, sgn):
            n = nb[idx]; b1, b2, b3 = bs[idx, :, 0], bs[idx, :, 1], bs[idx, :, 2]
            isa = is_a[idx] > 0
            occ = jnp.any(a1[n] > 0, axis=1)
            coef = jnp.where(isa[:, None], sgn * (b1 * a1[n] + b3 * a3[n]), sgn * (b2 * bb2[n] + b3 * bb3[n]))
            self_ = jnp.where(isa & occ, b4[idx], 1.0)
            return self_[:, None] * zz[idx] + jnp.einsum("kj,kjn->kn", coef, zz[n])
        Ru = rows(iu, zu, dbl, emp, sd, sd, emp, 1.0)
        Rh = rows(ih, zh, emp, dbl, sd, sd, dbl, -1.0)
        sgn, ld = jnp.linalg.slogdet(jnp.concatenate([Ru, Rh], 0))
        par = jnp.sum(hole * sites) % 2
        return lj + ld + 1j * jnp.pi * ((sgn < 0) + par)
    return logpsi


if __name__ == "__main__":
    d = np.load(sys.argv[1]); P = {k: d[k] for k in d.files}
    if "back_site" not in P:                       # shell backflow (2, 4) -> per site
        P["back_site"] = np.broadcast_to(P["back"][P["shell"], :3][None], (int(P["L"]), len(P["shell"]), 3))
        P["b4"] = np.full(int(P["L"]), P["back"][0, 3])
    p = {k: jnp.asarray(np.asarray(P[k], np.float64)) for k in ("z", "w", "u", "back_site", "b4")}
    X = np.asarray(np.load(sys.argv[2])["x"], np.int8)
    lp = np.asarray(jax.vmap(lambda x: make_logpsi(P)(p, x))(jnp.asarray(X)))
    np.savez(sys.argv[3], x=X, logpsi=lp); print(X.shape, lp[:3])
