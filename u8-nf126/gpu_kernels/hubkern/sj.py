"""Slater-Jastrow VMC on the GPU (CuPy + raw CUDA kernels in kernels.cu)."""
import os
import numpy as np
import cupy as cp

_SRC = open(os.path.join(os.path.dirname(__file__), "kernels.cu")).read()
_MODULES = {}


def module(real="double", nmax=32, in_t=None):
    key = (real, nmax, in_t)
    if key not in _MODULES:
        opts = ("-std=c++14", f"-DREAL={real}", f"-DNMAX={nmax}")
        if in_t:
            opts += (f"-DIN_T={in_t}",)
        _MODULES[key] = cp.RawModule(code=_SRC, options=opts)
    return _MODULES[key]


def uhf_orbitals(lat, Nup, Ndn, U, iters=500, mix=0.5, seed=0, init="afm", tol=1e-10):
    """Unrestricted Hartree-Fock orbitals (L x N per spin) used to start the Slater part."""
    rng = np.random.default_rng(seed)
    K = lat.hopping_matrix()
    K = 0.5 * (K + K.T)
    L = lat.L
    stag = np.array([(-1) ** (x + y) for x, y in lat.coords], dtype=float)
    if init == "afm":
        m = 0.3 * stag
    else:
        m = 0.3 * rng.standard_normal(L)
    n0 = (Nup + Ndn) / L
    nu, nd = n0 / 2 + m / 2, n0 / 2 - m / 2
    for _ in range(iters):
        eu, vu = np.linalg.eigh(K + U * np.diag(nd))
        ed, vd = np.linalg.eigh(K + U * np.diag(nu))
        nu2 = (vu[:, :Nup] ** 2).sum(1)
        nd2 = (vd[:, :Ndn] ** 2).sum(1)
        diff = np.abs(nu2 - nu).max() + np.abs(nd2 - nd).max()
        nu, nd = mix * nu2 + (1 - mix) * nu, mix * nd2 + (1 - mix) * nd
        if diff < tol:
            break
    E = eu[:Nup].sum() + ed[:Ndn].sum() - U * (nu * nd).sum()
    return vu[:, :Nup].copy(), vd[:, :Ndn].copy(), E


class SlaterJastrowGPU:
    """psi(x) = det Phi_up[R_up] det Phi_dn[R_dn] exp(-1/2 n.V.n - g D).

    Parameters: phi_up (L, Nup), phi_dn (L, Ndn), v (ncls,) with v[0] (on-site)
    fixed to 0, and g. V[i, j] = v[cls[i, j]].
    """

    def __init__(self, lat, Nup, Ndn, U, nwalkers=4096, dtype="double", seed=0, warps_per_block=4):
        self.lat, self.Nup, self.Ndn, self.U = lat, Nup, Ndn, U
        self.L = lat.L
        self.B = nwalkers
        self.real = dtype
        self.np_real = np.float64 if dtype == "double" else np.float32
        self.nmax = max(Nup, Ndn)
        self.mod = module(dtype, self.nmax)
        self.k_sweep = self.mod.get_function("sj_sweep")
        self.k_meas = self.mod.get_function("sj_measure")
        self.k_sm = self.mod.get_function("sj_sweep_measure")
        self.nbr = cp.asarray(lat.nn, dtype=cp.int32)
        hn, ha = lat.hopping()
        self.hnbr = cp.asarray(hn, dtype=cp.int32)
        self.hamp = cp.asarray(ha, dtype=self.np_real)
        self.cls, self.ncls = lat.jastrow_classes()
        self.cls_gpu = cp.asarray(self.cls)
        P = np.zeros((self.L, self.ncls, self.L))
        P[np.arange(self.L)[:, None], self.cls, np.arange(self.L)[None, :]] = 1.0
        self.cls_proj = cp.asarray(P.reshape(self.L, -1))  # n @ cls_proj -> (B, ncls, L)
        self.wpb = warps_per_block
        rs = sizeof = 8 if dtype == "double" else 4
        nm = self.nmax
        per = rs * (nm * 2 * nm + 2 * nm * nm + self.L + 2 * nm) + 4 * (2 * self.L + 2 * nm)
        self.warp_smem = (per + 15) & ~15
        while self.wpb > 1 and self.wpb * self.warp_smem > 48 * 1024:
            self.wpb //= 2
        self.phi_up = np.zeros((self.L, Nup))
        self.phi_dn = np.zeros((self.L, Ndn))
        self.v = np.zeros(self.ncls)
        self.g = 0.0
        self.seed = seed
        self.pos = None
        self.rng = cp.asarray(np.random.default_rng(seed).integers(1, 2**63, size=self.B, dtype=np.int64)).view(cp.uint64)
        self.acc = cp.zeros(self.B, dtype=cp.int32)

    # ---- parameters -------------------------------------------------------
    @property
    def nparams(self):
        return self.L * (self.Nup + self.Ndn) + (self.ncls - 1) + 1

    def get_params(self):
        return np.concatenate([self.phi_up.ravel(), self.phi_dn.ravel(), self.v[1:], [self.g]])

    def set_params(self, p):
        p = np.asarray(p, dtype=np.float64)
        a = self.L * self.Nup
        b = a + self.L * self.Ndn
        self.phi_up = p[:a].reshape(self.L, self.Nup).copy()
        self.phi_dn = p[a:b].reshape(self.L, self.Ndn).copy()
        self.v = np.concatenate([[0.0], p[b:b + self.ncls - 1]])
        self.g = float(p[-1])
        self._upload()

    def _upload(self):
        phi = np.zeros((2, self.L, self.nmax))
        phi[0, :, :self.Nup] = self.phi_up
        phi[1, :, :self.Ndn] = self.phi_dn
        self.phi_gpu = cp.asarray(phi, dtype=self.np_real)
        self.V_gpu = cp.asarray(self.v[self.cls], dtype=self.np_real)

    # ---- walkers ----------------------------------------------------------
    def init_walkers(self, max_tries=50):
        self._upload()
        rng = np.random.default_rng(self.seed + 1)
        pos = np.zeros((self.B, 2, self.nmax), dtype=np.int32)
        for w in range(self.B):
            pos[w, 0, :self.Nup] = rng.choice(self.L, self.Nup, replace=False)
            pos[w, 1, :self.Ndn] = rng.choice(self.L, self.Ndn, replace=False)
        self.pos = cp.asarray(pos)
        for _ in range(max_tries):
            m = self.measure(gradients=False)
            bad = cp.asnumpy(m["sign"] == 0)
            if not bad.any():
                return
            pos = cp.asnumpy(self.pos)
            for w in np.nonzero(bad)[0]:
                pos[w, 0, :self.Nup] = rng.choice(self.L, self.Nup, replace=False)
                pos[w, 1, :self.Ndn] = rng.choice(self.L, self.Ndn, replace=False)
            self.pos = cp.asarray(pos)
        raise RuntimeError("could not find walkers with nonzero amplitude")

    def _grid(self):
        return ((self.B + self.wpb - 1) // self.wpb,), (32 * self.wpb,)

    def sweep(self, nsweeps=1):
        """nsweeps * (Nup + Ndn) single-electron Metropolis moves per walker."""
        grid, block = self._grid()
        nsteps = int(nsweeps * (self.Nup + self.Ndn))
        self.k_sweep(grid, block,
                     (self.phi_gpu, self.V_gpu, self.np_real(self.g), self.nbr,
                      np.int32(self.L), np.int32(self.nbr.shape[1]), np.int32(self.Nup), np.int32(self.Ndn),
                      self.pos, self.rng, np.int32(self.B), np.int32(nsteps), self.acc),
                     shared_mem=self.wpb * self.warp_smem)

    def _outputs(self, gradients):
        B, L = self.B, self.L
        return (cp.empty(B, dtype=self.np_real), cp.empty(B, dtype=cp.float64), cp.empty(B, dtype=cp.int32),
                cp.empty((B, 2, L), dtype=cp.int8),
                cp.empty((B, 2, L, self.nmax), dtype=self.np_real) if gradients else None)

    def _pack(self, outs, gradients):
        eloc, logpsi, sign, occ, dphi = outs
        out = dict(eloc=eloc, logpsi=logpsi, sign=sign, occ=occ)
        if gradients:
            out["O"] = self.log_derivatives(dphi, occ)
        return out

    def measure(self, gradients=True):
        """Local energy etc. at the current walkers (recomputes inverses from scratch)."""
        grid, block = self._grid()
        outs = self._outputs(gradients)
        eloc, logpsi, sign, occ, dphi = outs
        self.k_meas(grid, block,
                    (self.phi_gpu, self.V_gpu, self.np_real(self.g), self.hnbr, self.hamp,
                     np.int32(self.L), np.int32(self.hnbr.shape[1]), np.int32(self.Nup), np.int32(self.Ndn),
                     self.np_real(self.U), self.pos, np.int32(self.B),
                     eloc, logpsi, sign, occ, dphi if gradients else np.uint64(0)),
                    shared_mem=self.wpb * self.warp_smem)
        return self._pack(outs, gradients)

    def sweep_measure(self, nsweeps=1, gradients=True):
        """Fused sweep + measure (one inverse per walker per call); logpsi is tracked through
        the accepted moves, so it carries Sherman-Morrison round-off of order nsteps*eps."""
        grid, block = self._grid()
        outs = self._outputs(gradients)
        eloc, logpsi, sign, occ, dphi = outs
        nsteps = int(nsweeps * (self.Nup + self.Ndn))
        self.k_sm(grid, block,
                  (self.phi_gpu, self.V_gpu, self.np_real(self.g), self.nbr, np.int32(self.nbr.shape[1]),
                   self.hnbr, self.hamp,
                   np.int32(self.L), np.int32(self.hnbr.shape[1]), np.int32(self.Nup), np.int32(self.Ndn),
                   self.np_real(self.U), self.pos, self.rng, np.int32(self.B), np.int32(nsteps), self.acc,
                   eloc, logpsi, sign, occ, dphi if gradients else np.uint64(0)),
                  shared_mem=self.wpb * self.warp_smem)
        return self._pack(outs, gradients)

    def log_derivatives(self, dphi, occ):
        B, L = self.B, self.L
        n = occ.astype(cp.float64).sum(1)  # (B, L)
        Ov = -0.5 * ((n @ self.cls_proj).reshape(B, self.ncls, L) * n[:, None, :]).sum(2)  # (B, ncls)
        D = (occ[:, 0].astype(cp.float64) * occ[:, 1]).sum(1)
        return cp.concatenate([dphi[:, 0, :, :self.Nup].reshape(B, -1).astype(cp.float64),
                               dphi[:, 1, :, :self.Ndn].reshape(B, -1).astype(cp.float64),
                               Ov[:, 1:], -D[:, None]], axis=1)
