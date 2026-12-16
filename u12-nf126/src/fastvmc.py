"""Fast VMC for the stripe Jastrow+backflow state: rows kept at fixed positions, G = Z A^{-1} (2L x n)
updated by Woodbury on accepted hops, ratios from 16x16 determinants gathered from G.
Signs follow stripe_state.logpsi1 (sorted rows, (-1)^{sum of hole sites}) and NetKet's orbital order."""
import jax
import jax.numpy as jnp
import numpy as np
from stripe_state import neighbours

OPP = np.array([1, 0, 3, 2])


def tables(lx, ly):
    L = lx * ly
    nb, shell = neighbours(lx, ly)
    S = np.zeros((L, 4, 8), np.int32)
    for a in range(L):
        for d in range(4):
            b = nb[a, d]
            S[a, d] = [a, b] + [nb[a, k] for k in range(4) if k != d] + [nb[b, k] for k in range(4) if k != OPP[d]]
    return nb, shell, S


class FastVMC:
    def __init__(self, lx, ly, n_up, n_dn, U, t=1.0):
        self.lx, self.ly, self.L = lx, ly, lx * ly
        self.n_up, self.n_dn = n_up, n_dn
        self.n_h = self.L - n_dn
        self.n = n_up + self.n_h
        nb, shell, S = tables(lx, ly)
        self.nb, self.shell, self.S = jnp.asarray(nb), jnp.asarray(shell), jnp.asarray(S)
        self.U, self.t = U, t
        # all hops: (spin, a, d)
        a, d = np.meshgrid(np.arange(self.L), np.arange(4), indexing="ij")
        self.hop_a = jnp.asarray(np.tile(a.ravel(), 2))
        self.hop_d = jnp.asarray(np.tile(d.ravel(), 2))
        self.hop_s = jnp.asarray(np.repeat([0, 1], a.size))   # 0 = up, 1 = down

    # ---- row coefficients -------------------------------------------------
    def coef(self, p, nu, nd, s, t):
        """Coefficients (5,) and Zfull row indices (5,) of the row of type t (0 up, 1 hole) at site s."""
        b = p["back"]
        if b.ndim == 3:
            b = b[(s % self.ly) % b.shape[0]]
        nbs = self.nb[s]
        doub_s, hol_s = nu[s] * nd[s], (1 - nu[s]) * (1 - nd[s])
        sup_s = nu[s] * (1 - nd[s])
        nun, ndn = nu[nbs], nd[nbs]
        dn_, hn, sd = nun * ndn, (1 - nun) * (1 - ndn), (1 - nun) * ndn
        b1, b2, b3, b14 = b[self.shell, 0], b[self.shell, 1], b[self.shell, 2], b[0, 3]
        occ_u = (hn.sum() > 0)
        cu = doub_s * (b1 * hn + b3 * sd) + sup_s * (b2 * sd + b3 * hn)
        c0u = doub_s * jnp.where(occ_u, b14, 1.0) + sup_s
        occ_h = (dn_.sum() > 0)
        ch = -(hol_s * (b1 * dn_ + b3 * sd) + sup_s * (b2 * sd + b3 * dn_))
        c0h = hol_s * jnp.where(occ_h, b14, 1.0) + sup_s
        c = jnp.where(t == 0, jnp.concatenate([c0u[None], cu]), jnp.concatenate([c0h[None], ch]))
        idx = jnp.concatenate([s[None], nbs]) + t * self.L
        return c, idx

    def all_rows(self, p, nu, nd):
        L = self.L
        sites = jnp.arange(L)
        cu, iu = jax.vmap(lambda s: self.coef(p, nu, nd, s, 0))(sites)
        ch, ih = jax.vmap(lambda s: self.coef(p, nu, nd, s, 1))(sites)
        Z = p["Z"]
        return jnp.einsum("ik,ikn->in", cu, Z[iu]), jnp.einsum("ik,ikn->in", ch, Z[ih])

    def logj(self, p, nu, nd):
        dt = p["Z"].dtype
        s = (nu + nd - 1).astype(dt)
        m = (nu - nd + 1).astype(dt)
        return 0.5 * s @ p["V"] @ s + 0.5 * m @ p["Vz"] @ m

    # ---- chain state ------------------------------------------------------
    def init_one(self, p, x):
        L = self.L
        nd, nu = x[:L].astype(jnp.int32), x[L:].astype(jnp.int32)
        rowU = jnp.where(nu == 1, jnp.cumsum(nu) - 1, -1)
        hole = 1 - nd
        rowH = jnp.where(hole == 1, jnp.cumsum(hole) - 1 + self.n_up, -1)
        return self.refresh_one(p, dict(nu=nu, nd=nd, rowU=rowU, rowH=rowH, sgn=jnp.array(1.0), logabs=jnp.array(0.0)),
                                fresh_sign=True)

    def refresh_one(self, p, st, fresh_sign=False):
        Ru, Rh = self.all_rows(p, st["nu"], st["nd"])
        n = self.n
        A = jnp.zeros((n, p["Z"].shape[1]), Ru.dtype)
        A = A.at[jnp.where(st["rowU"] >= 0, st["rowU"], n)].set(Ru, mode="drop")
        A = A.at[jnp.where(st["rowH"] >= 0, st["rowH"], n)].set(Rh, mode="drop")
        sgnA, lad = jnp.linalg.slogdet(A)
        Ainv = jnp.linalg.inv(A)
        G = p["Z"] @ Ainv
        lj = self.logj(p, st["nu"], st["nd"])
        dt = p["Z"].dtype
        st = dict(st, G=G, logabs=lad + lj, Vs=p["V"] @ (st["nu"] + st["nd"] - 1).astype(dt),
                  Vzm=p["Vz"] @ (st["nu"] - st["nd"] + 1).astype(dt))
        if fresh_sign:
            hsum = jnp.sum(jnp.where(st["rowH"] >= 0, jnp.arange(self.L), 0))
            st["perm"] = jnp.where(hsum % 2 == 1, -1.0, 1.0)  # rows sorted at init
        st["sgn"] = sgnA * st["perm"]
        return st

    # ---- a hop: ratio data ------------------------------------------------
    def hop_ratio(self, p, st, sp, a, d):
        """psi(x')/psi(x) pieces for moving a spin-sp electron from a to nb[a,d]. Returns
        (valid, logabs_ratio, sign_ratio, upd) where upd holds what an accepted update needs."""
        nu, nd, G = st["nu"], st["nd"], st["G"]
        L, n = self.L, self.n
        b = self.nb[a, d]
        occ = jnp.where(sp == 0, nu, nd)
        valid = (occ[a] == 1) & (occ[b] == 0)
        nu2 = jnp.where(sp == 0, nu.at[a].set(0).at[b].set(1), nu)
        nd2 = jnp.where(sp == 1, nd.at[a].set(0).at[b].set(1), nd)
        rowU2 = jnp.where(sp == 0, st["rowU"].at[b].set(st["rowU"][a]).at[a].set(-1), st["rowU"])
        rowH2 = jnp.where(sp == 1, st["rowH"].at[a].set(st["rowH"][b]).at[b].set(-1), st["rowH"])
        sites = self.S[a, d]                                   # (8,)
        ss = jnp.concatenate([sites, sites])
        tt = jnp.concatenate([jnp.zeros(8, jnp.int32), jnp.ones(8, jnp.int32)])
        K = jnp.where(tt == 0, rowU2[ss], rowH2[ss])
        real = K >= 0
        Kc = jnp.where(real, K, 0)
        c, idx = jax.vmap(lambda s_, t_: self.coef(p, nu2, nd2, s_, t_))(ss, tt)   # (16,5)
        RG = jnp.einsum("pk,pkn->pn", c, G[idx])               # Rnew Ainv  (16, n)
        eye = jnp.eye(16, dtype=G.dtype)
        M = jnp.where(real[:, None], RG[:, Kc], eye)
        sM, lM = jnp.linalg.slogdet(M)
        between = lambda occv: jnp.sum(jnp.where((jnp.arange(L) > jnp.minimum(a, b)) & (jnp.arange(L) < jnp.maximum(a, b)),
                                                 occv, 0))
        nup_btw = between(nu)
        nh_btw = between(1 - nd)
        flip = jnp.where(sp == 0, nup_btw % 2, (nh_btw + a + b) % 2)
        perm_r = jnp.where(flip == 1, -1.0, 1.0)
        Vs, Vzm = st["Vs"], st["Vzm"]
        sgn_m = jnp.where(sp == 0, 1.0, -1.0)
        V, Vz = p["V"], p["Vz"]
        dlj = (Vs[b] - Vs[a] + 0.5 * (V[a, a] + V[b, b] - 2 * V[a, b])
               + sgn_m * (Vzm[b] - Vzm[a]) + 0.5 * (Vz[a, a] + Vz[b, b] - 2 * Vz[a, b]))
        DA = jnp.where(real[:, None], RG - jax.nn.one_hot(Kc, n, dtype=G.dtype), 0.0)   # Delta Ainv (16, n)
        jw = jnp.where(sp == 0, nup_btw % 2, between(nd) % 2)
        upd = dict(dVs=V[:, b] - V[:, a], dVzm=sgn_m * (Vz[:, b] - Vz[:, a]), nu=nu2, nd=nd2, rowU=rowU2, rowH=rowH2, K=Kc, M=M, DA=DA, perm_r=perm_r,
                   jw=jnp.where(jw == 1, -1.0, 1.0))
        return valid, lM + dlj, sM * perm_r, upd

    def apply(self, st, acc, lr, sr, upd):
        G = st["G"]
        GK = G[:, upd["K"]]
        Minv = jnp.linalg.inv(upd["M"])
        G2 = G - GK @ (Minv @ upd["DA"])
        sel = lambda new, old: jnp.where(acc, new, old)
        return dict(Vs=sel(st["Vs"] + upd["dVs"], st["Vs"]), Vzm=sel(st["Vzm"] + upd["dVzm"], st["Vzm"]), nu=sel(upd["nu"], st["nu"]), nd=sel(upd["nd"], st["nd"]), rowU=sel(upd["rowU"], st["rowU"]),
                    rowH=sel(upd["rowH"], st["rowH"]), G=sel(G2, G), logabs=sel(st["logabs"] + lr, st["logabs"]),
                    sgn=sel(st["sgn"] * sr, st["sgn"]), perm=sel(st["perm"] * upd["perm_r"], st["perm"]))

    def step_one(self, p, st, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        sp = jax.random.bernoulli(k1).astype(jnp.int32)
        occ = jnp.where(sp == 0, st["nu"], st["nd"])
        a = jax.random.categorical(k2, jnp.where(occ == 1, 0.0, -jnp.inf))
        d = jax.random.randint(k3, (), 0, 4)
        valid, lr, sr, upd = self.hop_ratio(p, st, sp, a, d)
        acc = valid & (jnp.log(jax.random.uniform(k4)) < 2 * lr)
        return self.apply(st, acc, lr, sr, upd), acc

    # ---- local energy -----------------------------------------------------
    def eloc_one(self, p, st):
        def one(sp, a, d):
            valid, lr, sr, u = self.hop_ratio(p, st, sp, a, d)
            amp = -self.t * u["jw"]
            return jnp.where(valid, amp * sr * jnp.exp(lr), 0.0)
        vals = jax.lax.map(lambda z: jax.vmap(one)(*z),
                           (self.hop_s.reshape(-1, 64), self.hop_a.reshape(-1, 64), self.hop_d.reshape(-1, 64)))
        return self.U * jnp.sum(st["nu"] * st["nd"]) + vals.sum()

    def x_of(self, st):
        return jnp.concatenate([st["nd"], st["nu"]]).astype(jnp.int8)
