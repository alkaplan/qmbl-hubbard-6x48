"""Slater-Jastrow-backflow state of varbench VMC-stripes (Tocchio et al.), in NetKet/QMBL conventions.
Particle-hole on spin down: rows = up electrons (asc site) then down holes (asc site); amplitude sign (-1)^{sum hole sites}."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def load_dump(path, lx=6, ly=48):
    tok = np.array(open(path).read().split(), dtype=float); p = [0]
    def take(n):
        a = tok[p[0]:p[0] + n]; p[0] += n; return a
    L, nup, nho, ioptir = take(4).astype(int); nel = nup + nho
    z = take(2 * L * nel).reshape(nel, 2 * L).T
    v = take(L * L).reshape(L, L).T
    vs = take(L * L).reshape(L, L).T
    indtnb = take(3).astype(int)
    ivicnb = take(L * 8 * 3).reshape(3, 8, L).transpose(2, 1, 0).astype(int) - 1
    back = take(8).reshape(4, 2).T
    ivicr = take(L * 8).reshape(8, L).T.astype(int)
    icord = take(L * 2).reshape(2, L).T.astype(int)
    assert p[0] == len(tok)
    c = icord - icord.min(0)
    assert c[:, 0].max() == ly - 1 and c[:, 1].max() == lx - 1
    nk = c[:, 1] * ly + c[:, 0]            # fortran site f -> netket site
    P = dict(L=L, nup=nup, nho=nho, nk=nk)
    zn = np.zeros_like(z); zn[nk] = z[:L]; zn[L + nk] = z[L:]
    P["z"] = zn
    for name, m in (("w", np.log(v)), ("u", np.log(vs))):
        mn = np.zeros_like(m); mn[np.ix_(nk, nk)] = m; P[name] = mn
    nbs = []
    for ii in range(2):
        nb = np.zeros((L, indtnb[ii]), int)
        nb[nk] = nk[ivicnb[:, :indtnb[ii], ii]]
        nbs.append(nb)
    P["nb"] = np.concatenate(nbs, 1)          # (L, 4): shell 0 = +-y (along 48), shell 1 = +-x (along 6)
    P["shell"] = np.concatenate([np.full(indtnb[ii], ii) for ii in range(2)])
    P["back"] = back
    return P

def fortran_to_x(iconf, nk):
    L = len(iconf); x = np.zeros(2 * L, np.int8)
    up = (iconf == 1) | (iconf == 2); dn = (iconf == 1) | (iconf == 0)
    x[nk] = dn; x[L + nk] = up
    return x

def init_params(P):
    """Variational parameters (pytree): orbitals z (2L, nel), density/spin Jastrow w, u (L, L), backflow back (2, 4)."""
    return {k: jnp.asarray(P[k]) for k in ("z", "w", "u", "back")}

def extend_params(P, params):
    """Record params -> general form: per-site backflow (back_site, b4_site) instead of per-shell back."""
    b = params["back"]; L = P["L"]; sh = jnp.asarray(P["shell"])
    out = {k: params[k] for k in ("z", "w", "u")}
    out["back_site"] = jnp.broadcast_to(b[sh, :3][None], (L, len(P["shell"]), 3))
    out["b4_site"] = jnp.full((L,), b[0, 3])
    return out

def make_logpsi(P):
    """Returns logpsi(params, x) for one NetKet SpinOrbitalFermions config x (2L,), x[:L] = n_down, x[L:] = n_up."""
    L, nup, nho = P["L"], P["nup"], P["nho"]
    nb = jnp.asarray(P["nb"]); sh = jnp.asarray(P["shell"]); sites = jnp.arange(L)
    def logpsi(params, x):
        z, w, u = params["z"], params["w"], params["u"]
        zu, zh = z[:L], z[L:]
        if "back_site" in params:                      # per-(site, neighbour slot) coefficients (L, 4, 3), b4 (L,)
            bs, b4s = params["back_site"], params["b4_site"]
        else:
            b = params["back"]
            bs = jnp.broadcast_to(b[sh, :3][None], (L, len(P["shell"]), 3))
            b4s = jnp.full((L,), b[0, 3])
        x = x.astype(jnp.float64)
        ndn, up = x[:L], x[L:]; hole = 1 - ndn
        dbl, emp, sd = up * ndn, hole * (1 - up), (1 - up) * ndn
        q = up - hole; s = up + hole - 1
        lj = 0.5 * q @ w @ q + 0.5 * s @ u @ s
        iu = jnp.nonzero(up, size=nup)[0]; ih = jnp.nonzero(hole, size=nho)[0]
        def rows(idx, zz, is_a, a1, a3, bb2, bb3, sgn):
            n = nb[idx]
            b1, b2, b3, b4 = bs[idx, :, 0], bs[idx, :, 1], bs[idx, :, 2], b4s[idx]
            isa = is_a[idx] > 0
            occ = jnp.any(a1[n] > 0, axis=1)
            coef_a = sgn * (b1 * a1[n] + b3 * a3[n])     # Fortran backflow  (doublon up-row / empty hole-row)
            coef_b = sgn * (b2 * bb2[n] + b3 * bb3[n])   # Fortran backflowb (singly-up site)
            coef = jnp.where(isa[:, None], coef_a, coef_b)
            self_ = jnp.where(isa & occ, b4, 1.0)
            return self_[:, None] * zz[idx] + jnp.einsum("kj,kjn->kn", coef, zz[n])
        Ru = rows(iu, zu, dbl, emp, sd, sd, emp, 1.0)
        Rh = rows(ih, zh, emp, dbl, sd, sd, dbl, -1.0)
        sgn, ld = jnp.linalg.slogdet(jnp.concatenate([Ru, Rh], 0))
        par = jnp.sum(hole * sites) % 2
        return lj + ld + 1j * jnp.pi * ((sgn < 0) + par)
    return logpsi

def save_npz(P, path):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in P.items()})

def load_npz(path):
    d = np.load(path); P = {k: d[k] for k in d.files}
    for k in ("L", "nup", "nho"): P[k] = int(P[k])
    return P
