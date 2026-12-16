"""Local energy of the sjb.py stripe state by low-rank determinant ratios (one inverse per configuration), and the
one-Lanczos-step state log[(1 + alpha H) psi](x) = log psi(x) + log(1 + alpha E_loc(x)), in the same conventions.

Ratios: for a hop a->b only the rows of the 8 sites {a, b} + neighbours(a) + neighbours(b) change (the backflow
reaches one shell), so psi(x')/psi(x) = det_16x16(new rows . M^-1 at the changed row positions) x Jastrow ratio,
with the moved row kept at its old position. The hop's fermion sign: up hops +1 (row reordering cancels NetKet's
Jordan-Wigner string); down hops -1 (hole-row reordering x JW x (-1)^(sum hole sites) = -1 for any a, b)."""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def hop_list(bonds, t=1.0):
    """Directed same-spin hops a->b of H = -sum t s (c+_i c_j + h.c.): (a, b, -t s, spin) with spin 0 up, 1 down."""
    out = []
    for i, j, s in bonds:
        for x, y in ((i, j), (j, i)):
            for spin in (0, 1):
                out.append((x, y, -t * s, spin))
    a, b, w, sp = (np.asarray(v) for v in zip(*out))
    return a, b, w.astype(float), sp


def make_fast(P, bonds, U, t=1.0):
    """Returns one(params, x) -> (log psi, E_loc) for one config, eloc(params, X), logpsi_lanczos(params, X)
    (params as sjb.init_params plus 'alpha' for the Lanczos state)."""
    L, nup, nho = P["L"], P["nup"], P["nho"]
    nb_np = np.asarray(P["nb"])
    nb = jnp.asarray(nb_np)
    sh = jnp.asarray(P["shell"])
    a_np, b_np, w_np, s_np = hop_list(bonds, t)
    ha, hb, hw, hs = (jnp.asarray(v) for v in (a_np, b_np, w_np, s_np))
    S_np = []
    for a_, b_ in zip(a_np, b_np):
        lst = [a_, b_] + [s for s in nb_np[a_] if s != b_] + [s for s in nb_np[b_] if s != a_]
        assert len(set(lst)) == len(lst) == 8, "needs a lattice without triangles and >= 3 sites per direction"
        S_np.append(lst)
    Shop = jnp.asarray(np.array(S_np))
    sites = jnp.arange(L)

    def coefs(upf, dnf, s, back):
        """Coefficients of the up row and of the hole row at sites s over z[[s, nb(s)]] (resp. z[L + ...])."""
        b1, b2, b3, b4 = back[sh, 0], back[sh, 1], back[sh, 2], back[0, 3]
        n = nb[s]
        us, ds = upf(s), dnf(s)
        un, dn_ = upf(n), dnf(n)
        Ds, Es = us * ds, (1 - us) * (1 - ds)
        En, Dn, Sdn = (1 - un) * (1 - dn_), un * dn_, (1 - un) * dn_
        wu = jnp.where(Ds[..., None] > 0, b1 * En + b3 * Sdn, b2 * Sdn + b3 * En)
        cu = jnp.where((Ds > 0) & (En.sum(-1) > 0), b4, 1.0)
        wd = -jnp.where(Es[..., None] > 0, b1 * Dn + b3 * Sdn, b2 * Sdn + b3 * Dn)
        cd = jnp.where((Es > 0) & (Dn.sum(-1) > 0), b4, 1.0)
        idx = jnp.concatenate([s[..., None], n], -1)
        return (jnp.concatenate([cu[..., None], wu], -1), idx,
                jnp.concatenate([cd[..., None], wd], -1), idx + L, us, ds)

    def one(params, xi):
        z, back = params["z"], params["back"]
        w = 0.5 * (params["w"] + params["w"].T)          # log psi only sees the symmetric parts
        u = 0.5 * (params["u"] + params["u"].T)
        dn = xi[:L].astype(jnp.int32)
        up = xi[L:].astype(jnp.int32)
        cu, iu_idx, cd, ih_idx, _, _ = coefs(lambda s: up[s], lambda s: dn[s], sites, back)
        iu = jnp.nonzero(up > 0, size=nup)[0]
        ih = jnp.nonzero(dn == 0, size=nho)[0]
        M = jnp.concatenate([jnp.einsum("rk,rkc->rc", cu[iu], z[iu_idx[iu]]),
                             jnp.einsum("rk,rkc->rc", cd[ih], z[ih_idx[ih]])], 0)
        s0, l0 = jnp.linalg.slogdet(M)
        G = z @ jnp.linalg.inv(M)                        # (2L, N): z rows times M^-1
        pos_u = jnp.cumsum(up) - 1
        pos_h = nup + jnp.cumsum(1 - dn) - 1
        hole = 1 - dn
        q = (up - hole).astype(jnp.float64)
        sv = (up + hole - 1).astype(jnp.float64)
        hq, hsv = w @ q, u @ sv
        lj = 0.5 * q @ hq + 0.5 * sv @ hsv

        def hop(a, b, wt, spin, S):
            isup = spin == 0
            valid = jnp.where(isup, (up[a] == 1) & (up[b] == 0), (dn[a] == 1) & (dn[b] == 0))
            upn = lambda s: up[s] + jnp.where(isup, (s == b).astype(jnp.int32) - (s == a), 0)
            dnn = lambda s: dn[s] + jnp.where(isup, 0, (s == b).astype(jnp.int32) - (s == a))
            c_u, i_u, c_d, i_d, us, ds = coefs(upn, dnn, S, back)
            coef = jnp.concatenate([c_u, c_d], 0)
            idx = jnp.concatenate([i_u, i_d], 0)
            ex = jnp.concatenate([us == 1, ds == 0], 0)
            pu = jnp.where(isup & (S == b), pos_u[a], pos_u[S])
            ph = jnp.where((~isup) & (S == a), pos_h[b], pos_h[S])
            pos = jnp.clip(jnp.concatenate([pu, ph], 0), 0, nup + nho - 1)
            A = jnp.einsum("km,kml->kl", coef, G[idx][:, :, pos])
            N = jnp.where(ex[:, None] & ex[None, :], A, jnp.eye(16))
            r = jnp.linalg.det(N)
            # q: up hop a->b and down hop a->b both move q by -1 at a, +1 at b; s: up +-1, down -+1
            quad = 0.5 * (w[a, a] + w[b, b] - 2 * w[a, b]) + 0.5 * (u[a, a] + u[b, b] - 2 * u[a, b])
            dj = hq[b] - hq[a] + jnp.where(isup, hsv[b] - hsv[a], hsv[a] - hsv[b]) + quad
            return jnp.where(valid, wt * r * jnp.exp(dj) * jnp.where(isup, 1.0, -1.0), 0.0)

        el = U * jnp.sum(up * dn) + jax.vmap(hop)(ha, hb, hw, hs, Shop).sum()
        par = jnp.sum(hole * sites) % 2
        logpsi = l0 + lj + 1j * jnp.pi * ((s0 < 0) + par)
        return logpsi, el

    def eloc(params, X):
        return jax.vmap(lambda xi: one(params, xi))(jnp.asarray(X))[1]

    def logpsi_lanczos(params, X):
        lp, el = jax.vmap(lambda xi: one(params, xi))(jnp.asarray(X))
        return lp + jnp.log((1.0 + params["alpha"] * el).astype(jnp.complex128))

    return one, eloc, logpsi_lanczos
