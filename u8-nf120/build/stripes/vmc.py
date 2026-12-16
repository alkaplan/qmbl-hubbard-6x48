"""Metropolis sampling of |psi|^2 for the sjb.py stripe state with low-rank updates: a proposed same-spin NN hop
costs a 16x16 determinant (fastel's ratio), an accepted one a Woodbury update of M^-1 (rows of 8 sites change).
M and M^-1 are rebuilt from scratch once per sweep."""
import numpy as np
import jax
import jax.numpy as jnp
from fastel import hop_list

jax.config.update("jax_enable_x64", True)


def make_sampler(P, bonds):
    L, nup, nho = P["L"], P["nup"], P["nho"]
    N = nup + nho
    nb_np = np.asarray(P["nb"]); nb = jnp.asarray(nb_np); sh = jnp.asarray(P["shell"])
    a_np, b_np, _, s_np = hop_list(bonds)
    S_np = np.array([[a_, b_] + [s for s in nb_np[a_] if s != b_] + [s for s in nb_np[b_] if s != a_]
                     for a_, b_ in zip(a_np, b_np)])
    ha, hb, hs, Shop = (jnp.asarray(v) for v in (a_np, b_np, s_np, S_np))
    nh = len(a_np)
    sites = jnp.arange(L)

    def coefs(up, dn, s, back):
        b1, b2, b3, b4 = back[sh, 0], back[sh, 1], back[sh, 2], back[0, 3]
        n = nb[s]
        us, ds, un, dn_ = up[s], dn[s], up[n], dn[n]
        Ds, Es = us * ds, (1 - us) * (1 - ds)
        En, Dn, Sdn = (1 - un) * (1 - dn_), un * dn_, (1 - un) * dn_
        wu = jnp.where(Ds[..., None] > 0, b1 * En + b3 * Sdn, b2 * Sdn + b3 * En)
        cu = jnp.where((Ds > 0) & (En.sum(-1) > 0), b4, 1.0)
        wd = -jnp.where(Es[..., None] > 0, b1 * Dn + b3 * Sdn, b2 * Sdn + b3 * Dn)
        cd = jnp.where((Es > 0) & (Dn.sum(-1) > 0), b4, 1.0)
        idx = jnp.concatenate([s[..., None], n], -1)
        return (jnp.concatenate([cu[..., None], wu], -1), idx,
                jnp.concatenate([cd[..., None], wd], -1), idx + L, us, ds)

    def scratch(params, up, dn):
        z = params["z"]
        cu, iu_idx, cd, ih_idx, _, _ = coefs(up, dn, sites, params["back"])
        iu = jnp.nonzero(up > 0, size=nup)[0]
        ih = jnp.nonzero(dn == 0, size=nho)[0]
        M = jnp.concatenate([jnp.einsum("rk,rkc->rc", cu[iu], z[iu_idx[iu]]),
                             jnp.einsum("rk,rkc->rc", cd[ih], z[ih_idx[ih]])], 0)
        pos_u = jnp.where(up > 0, jnp.cumsum(up) - 1, 0)
        pos_h = jnp.where(dn == 0, nup + jnp.cumsum(1 - dn) - 1, 0)
        return M, jnp.linalg.inv(M), pos_u, pos_h

    def step(params, st, key):
        up, dn, M, Mi, pos_u, pos_h = st
        z, w, u = params["z"], params["w"], params["u"]
        k1, k2 = jax.random.split(key)
        h = jax.random.randint(k1, (), 0, nh)
        a, b, spin, S = ha[h], hb[h], hs[h], Shop[h]
        isup = spin == 0
        valid = jnp.where(isup, (up[a] == 1) & (up[b] == 0), (dn[a] == 1) & (dn[b] == 0))
        dvec = (sites == b).astype(jnp.int32) - (sites == a)
        up2 = jnp.where(isup & valid, up + dvec, up)
        dn2 = jnp.where((~isup) & valid, dn + dvec, dn)
        c_u, i_u, c_d, i_d, us, ds = coefs(up2, dn2, S, params["back"])
        coef = jnp.concatenate([c_u, c_d], 0)
        idx = jnp.concatenate([i_u, i_d], 0)
        ex = jnp.concatenate([us == 1, ds == 0], 0)
        pu = jnp.where(isup & (S == b), pos_u[a], pos_u[S])
        ph = jnp.where((~isup) & (S == a), pos_h[b], pos_h[S])
        pos = jnp.clip(jnp.concatenate([pu, ph], 0), 0, N - 1)
        newrows = jnp.einsum("km,kmc->kc", coef, z[idx])                 # (16, N)
        A = newrows @ Mi[:, pos]
        r = jnp.linalg.det(jnp.where(ex[:, None] & ex[None, :], A, jnp.eye(16)))
        hole, hole2 = 1 - dn, 1 - dn2
        q, q2 = up - hole, up2 - hole2
        s1, s2 = up + hole - 1, up2 + hole2 - 1
        dj = (0.5 * (q2 @ w @ q2 - q @ w @ q) + 0.5 * (s2 @ u @ s2 - s1 @ u @ s1))
        prob = (r * r) * jnp.exp(2 * dj)
        acc = valid & (jax.random.uniform(k2) < prob)
        # Woodbury: M' = M + E D, D = (newrows - M[pos]) on present rows
        D = jnp.where(ex[:, None], newrows - M[pos], 0.0)
        D = jnp.where(acc, D, 0.0)
        # duplicate clipped positions only occur for absent rows (D = 0 there): dedupe by masking
        W = jnp.eye(16) + D @ Mi[:, pos]
        Mi2 = Mi - Mi[:, pos] @ jnp.linalg.solve(W, D @ Mi)
        M2 = M.at[pos].add(D)
        pos_u2 = jnp.where(acc & isup, pos_u.at[b].set(pos_u[a]), pos_u)
        pos_h2 = jnp.where(acc & (~isup), pos_h.at[a].set(pos_h[b]), pos_h)
        up3 = jnp.where(acc, up2, up)
        dn3 = jnp.where(acc, dn2, dn)
        return (up3, dn3, M2, Mi2, pos_u2, pos_h2), acc

    def sweep_one(params, up, dn, key, n_steps):
        st = (up, dn) + scratch(params, up, dn)
        keys = jax.random.split(key, n_steps)
        st, acc = jax.lax.scan(lambda s, k: step(params, s, k), st, keys)
        return st[0], st[1], acc.mean()

    @jax.jit
    def sweep(params, up, dn, keys, n_steps=L):
        return jax.vmap(lambda u_, d_, k: sweep_one(params, u_, d_, k, n_steps))(up, dn, keys)

    return sweep


def random_configs(rng, n, L, nup, ndn):
    up = np.zeros((n, L), np.int32); dn = np.zeros((n, L), np.int32)
    for k in range(n):
        up[k, rng.choice(L, nup, replace=False)] = 1
        dn[k, rng.choice(L, ndn, replace=False)] = 1
    return up, dn


def to_x(up, dn):
    return np.concatenate([dn, up], 1).astype(np.int8)
