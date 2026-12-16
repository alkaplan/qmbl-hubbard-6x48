"""Auxiliary BdG (particle-hole) Hamiltonian of the stripe state, QMBL site order i = X*ly + Y,
stripes along Y (Fortran x). Reproduces Prep_stripes_wf.f ekdk for ieskin=2, iesfree=2, iesup=1."""
import numpy as np


def fortran_h(lx, ly, dd, dek, dup, muf=0.0, lam=6):
    L = lx * ly
    i = np.arange(L); X, Y = i // ly, i % ly
    H = np.zeros((2 * L, 2 * L))
    nbY = X * ly + (Y + 1) % ly
    nbX = ((X + 1) % lx) * ly + Y
    for j in (nbY, nbX):
        H[i, j] += -1; H[j, i] += -1
        H[i + L, j + L] += 1; H[j + L, i + L] += 1
    cosp = np.abs(np.cos(np.pi / lam * (Y + 0.5)))
    sinp = np.abs(np.sin(np.pi / lam * (Y + 0.5)))
    ss = (-1.0) ** (X + Y)
    af = dup * ss * (-1.0) ** (Y // lam) * sinp
    H[i, i] += -muf - dek[0] * cosp - dek[1] - af
    H[i + L, i + L] += muf + dek[0] * cosp + dek[1] - af
    for j, d in ((nbY, dd[0]), (nbX, dd[1])):
        f = d * np.abs(np.cos(np.pi / (2 * lam) * (Y + 1.0 + (j % ly))))
        H[i + L, j] += f; H[j, i + L] += f; H[i, j + L] += f; H[j + L, i] += f
    return H


def stripe_basis(lx, ly, ncls=6, lam=6, nnn=True):
    """Linear basis H = sum_k a_k H_k of a period-ncls (in Y) BdG Hamiltonian, Fortran sign conventions:
    hopping a>0 means -a c^dag c (up block -a, hole block +a); mu: up -a, hole +a; AF: -a ss (-1)^(Y//lam) on both;
    pairing: symmetric up-hole blocks. Returns (names, list of (2L,2L) arrays)."""
    L = lx * ly
    i = np.arange(L); X, Y = i // ly, i % ly
    y = Y % ncls
    ss = (-1.0) ** (X + Y) * (-1.0) ** (Y // lam)
    bonds = {"tY": X * ly + (Y + 1) % ly, "tX": ((X + 1) % lx) * ly + Y}
    if nnn:
        bonds["tXY+"] = ((X + 1) % lx) * ly + (Y + 1) % ly
        bonds["tXY-"] = ((X + 1) % lx) * ly + (Y - 1) % ly
    names, mats = [], []
    for c in range(ncls):
        m = y == c
        ii = i[m]
        for nm, j in bonds.items():
            jj = j[m]
            H = np.zeros((2 * L, 2 * L)); H[ii, jj] -= 1; H[jj, ii] -= 1; H[ii + L, jj + L] += 1; H[jj + L, ii + L] += 1
            names.append(f"{nm}{c}"); mats.append(H)
            H = np.zeros((2 * L, 2 * L))
            for a_, b_ in ((ii + L, jj), (jj, ii + L), (ii, jj + L), (jj + L, ii)):
                H[a_, b_] += 1
            names.append(f"d{nm[1:]}{c}"); mats.append(H)
        H = np.zeros((2 * L, 2 * L)); H[ii, ii] -= 1; H[ii + L, ii + L] += 1; names.append(f"mu{c}"); mats.append(H)
        H = np.zeros((2 * L, 2 * L)); H[ii, ii] -= ss[ii]; H[ii + L, ii + L] -= ss[ii]; names.append(f"af{c}"); mats.append(H)
        H = np.zeros((2 * L, 2 * L)); H[ii + L, ii] += 1; H[ii, ii + L] += 1; names.append(f"s{c}"); mats.append(H)
    return names, mats


def fortran_to_basis(names, dd, dek, dup, muf=0.0, lam=6):
    a = np.zeros(len(names))
    for k, nm in enumerate(names):
        c = int(nm[-1]); base = nm[:-1]
        if base in ("tY", "tX"):
            a[k] = 1.0
        elif base == "dY":
            a[k] = dd[0] * abs(np.cos(np.pi / lam * (c + 1.0)))
        elif base == "dX":
            a[k] = dd[1] * abs(np.cos(np.pi / lam * (c + 0.5)))
        elif base == "mu":
            a[k] = muf + dek[0] * abs(np.cos(np.pi / lam * (c + 0.5))) + dek[1]
        elif base == "af":
            a[k] = dup * abs(np.sin(np.pi / lam * (c + 0.5)))
    return a
