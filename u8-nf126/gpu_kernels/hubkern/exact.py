"""Brute-force reference (occupation basis, Jordan-Wigner signs) for small lattices."""
import itertools
import numpy as np


def configs(L, N):
    return [c for c in itertools.combinations(range(L), N)]


def sj_amplitudes(model):
    """Exact psi over all configurations; rows sorted by site (occupation-basis convention)."""
    L, Nu, Nd = model.L, model.Nup, model.Ndn
    cu, cd = configs(L, Nu), configs(L, Nd)
    V = model.v[model.cls]
    du = np.array([np.linalg.det(model.phi_up[list(c)]) if Nu else 1.0 for c in cu])
    dd = np.array([np.linalg.det(model.phi_dn[list(c)]) if Nd else 1.0 for c in cd])
    nu = np.zeros((len(cu), L)); nd = np.zeros((len(cd), L))
    for i, c in enumerate(cu): nu[i, list(c)] = 1
    for i, c in enumerate(cd): nd[i, list(c)] = 1
    n = nu[:, None, :] + nd[None, :, :]
    J = -0.5 * np.einsum("abi,ij,abj->ab", n, V, n) - model.g * np.einsum("ai,bi->ab", nu, nd)
    psi = du[:, None] * dd[None, :] * np.exp(J)
    return cu, cd, psi


def hamiltonian_apply(lat, U, cu, cd, psi):
    """(H psi) for H = sum hamp c^dag_b c_a + U sum n_up n_dn, JW ordering by site per spin."""
    hn, ha = lat.hopping()
    iu = {c: i for i, c in enumerate(cu)}
    idd = {c: i for i, c in enumerate(cd)}
    Hpsi = np.zeros_like(psi)

    def hops(conf):
        s = set(conf)
        for a in conf:
            for d in range(hn.shape[1]):
                b = hn[a, d]
                if b < 0 or b in s:
                    continue
                lo, hi = min(a, b), max(a, b)
                sgn = (-1) ** sum(1 for x in conf if lo < x < hi)
                new = tuple(sorted((s - {a}) | {b}))
                yield new, ha[a, d] * sgn

    for i, c in enumerate(cu):
        for new, amp in hops(c):
            Hpsi[iu[new], :] += amp * psi[i, :]
    for j, c in enumerate(cd):
        for new, amp in hops(c):
            Hpsi[:, idd[new]] += amp * psi[:, j]
    nu = np.zeros((len(cu), lat.L)); nd = np.zeros((len(cd), lat.L))
    for i, c in enumerate(cu): nu[i, list(c)] = 1
    for i, c in enumerate(cd): nd[i, list(c)] = 1
    Hpsi += U * (nu @ nd.T) * psi
    return Hpsi


def exact_energy(model):
    cu, cd, psi = sj_amplitudes(model)
    Hpsi = hamiltonian_apply(model.lat, model.U, cu, cd, psi)
    return float((psi * Hpsi).sum() / (psi * psi).sum()), (cu, cd, psi, Hpsi)


def ed_ground_state(lat, Nup, Ndn, U, k=1):
    """Lanczos ground state energy via scipy on the full sector (small systems only)."""
    import scipy.sparse.linalg as sla
    cu, cd = configs(lat.L, Nup), configs(lat.L, Ndn)
    shape = (len(cu), len(cd))

    def mv(x):
        return hamiltonian_apply(lat, U, cu, cd, x.reshape(shape)).ravel()

    op = sla.LinearOperator((shape[0] * shape[1],) * 2, matvec=mv, dtype=np.float64)
    return sla.eigsh(op, k=k, which="SA")[0]
