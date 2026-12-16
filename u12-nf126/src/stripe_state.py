"""Stripe Jastrow + backflow Slater state of Tocchio et al. (varbench vmc_hubbard, Main_stripes_wf.f,
particle-hole branch iopt>=0), ported to JAX for QMBL Hubbard rectangular lattices.

x: (B, 2L) int8, NetKet SpinOrbitalFermions order: x[:, :L] = n_dn, x[:, L:] = n_up, site i = X*ly + Y.
The Fortran site index k = xf + nx*yf with nx = ly coincides with i (xf = Y, yf = X).

Particle-hole: up electrons are particles (rows from Z[:L]), down holes are particles (rows from Z[L:]).
"""
import jax
import jax.numpy as jnp
import numpy as np


def neighbours(lx, ly):
    i = np.arange(lx * ly)
    X, Y = i // ly, i % ly
    # shell 1: Fortran x direction (Y +-1), shell 2: Fortran y direction (X +-1)
    nb = np.stack([X * ly + (Y + 1) % ly, X * ly + (Y - 1) % ly,
                   ((X + 1) % lx) * ly + Y, ((X - 1) % lx) * ly + Y], 1)
    shell = np.array([0, 0, 1, 1])
    return nb, shell


def make_params(f10, nel=None):
    L = f10["v"].shape[0]
    nel = nel or f10["nelup"] + f10["neldo"]
    return {
        "V": jnp.asarray(np.log(f10["v"])),       # density Jastrow, s = n - 1
        "Vz": jnp.asarray(np.log(f10["vsz"])),    # spin Jastrow, m = n_up - n_dn + 1
        "Z": jnp.asarray(f10["w"][:, :nel]),      # (2L, nel) occupied BdG orbitals
        "back": jnp.asarray(f10["back"][:2, :4]), # back(shell, channel)
    }


def build(lx, ly, n_up, n_dn):
    L = lx * ly
    nb_np, shell_np = neighbours(lx, ly)
    nb = jnp.asarray(nb_np)
    shell = jnp.asarray(shell_np)
    n_holes = L - n_dn
    nel = n_up + n_holes

    def rows(p, nu, nd):
        """Backflow rows for every site, for up particles (L, nel) and holes (L, nel)."""
        Zu, Zd = p["Z"][:L], p["Z"][L:]
        b = p["back"]
        doub = nu * nd
        hol = (1 - nu) * (1 - nd)
        sup = nu * (1 - nd)
        sdn = (1 - nu) * nd
        g = lambda a: a[nb]                     # (L, 4) neighbour values
        if b.ndim == 2:
            b = b[None]
        bs = b[(jnp.arange(L) % ly) % b.shape[0]]          # (L, 2, 4)
        b1, b2, b3 = bs[:, shell, 0], bs[:, shell, 1], bs[:, shell, 2]   # (L, 4)
        b14 = bs[:, 0, 3]
        # up-particle row: doublon (backflow) or single up (backflowb)
        hn, dn_, sd = g(hol), g(doub), g(sdn)
        occ_u = (hn.sum(1) > 0).astype(Zu.dtype)
        cu_d = b1 * hn + b3 * sd                       # doublon site
        cu_s = b2 * sd + b3 * hn                       # single-up site
        cu = doub[:, None] * cu_d + sup[:, None] * cu_s
        c0u = doub * (occ_u * b14 + (1 - occ_u)) + sup
        Ru = c0u[:, None] * Zu + jnp.einsum("ik,ikn->in", cu, Zu[nb])
        # hole row: holon (backflow) or single up (backflowb), hop = -1
        occ_h = (dn_.sum(1) > 0).astype(Zu.dtype)
        ch_h = -(b1 * dn_ + b3 * sd)
        ch_s = -(b2 * sd + b3 * dn_)
        ch = hol[:, None] * ch_h + sup[:, None] * ch_s
        c0h = hol * (occ_h * b14 + (1 - occ_h)) + sup
        Rh = c0h[:, None] * Zd + jnp.einsum("ik,ikn->in", ch, Zd[nb])
        return Ru, Rh

    def logpsi1(p, x):
        x = x.astype(jnp.int32)
        nd, nu = x[:L], x[L:]
        dt = p["Z"].dtype
        nuf, ndf = nu.astype(dt), nd.astype(dt)
        s = nuf + ndf - 1
        m = nuf - ndf + 1
        logj = 0.5 * s @ p["V"] @ s + 0.5 * m @ p["Vz"] @ m
        Ru, Rh = rows(p, nuf, ndf)
        iu = jnp.nonzero(nu, size=n_up, fill_value=0)[0]
        ih = jnp.nonzero(1 - nd, size=n_holes, fill_value=0)[0]
        A = jnp.concatenate([Ru[iu], Rh[ih]], 0)
        sgn, lad = jnp.linalg.slogdet(A)
        par = (ih.sum() % 2)
        neg = (sgn < 0).astype(jnp.int32) ^ par
        return logj + lad + 1j * jnp.pi * neg

    def logpsi(p, x):
        return jax.vmap(lambda xx: logpsi1(p, xx))(x)

    return logpsi
