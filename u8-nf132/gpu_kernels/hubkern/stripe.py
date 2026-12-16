"""GPU eloc / sampler for the 6x48 stripe Slater-Jastrow-backflow state in NetKet / qrec conventions
(stripes/sjb.py): x (2L,) with x[:L] = n_down, x[L:] = n_up; rows = up rows (asc site) then hole rows;
log J = 1/2 q.w.q + 1/2 s.u.s, q = n_up - hole, s = n_up + hole - 1; phase (-1)^(sum of hole sites).

    K = StripeKernel(P)                    # P from sjb.load_npz / load_dump (needs L, nup, nho, nb, shell)
    E = K.eloc(params, X)                  # (B,) fp64 local energies under H = -t sum c^dag c + U sum n n
    X = K.sample(params, X0, n_sweeps, key)
    lp = K.logpsi(params, X)               # complex, same as sjb.make_logpsi

params = {z (2L, L), w (L, L), u (L, L), back (2, 4)} or with back_site (L, 4, 3) [b1, b2, b3] and b4 / b4_site (L,).
One sweep = 2L Metropolis proposals.  Results are host numpy arrays.
"""
import zlib
import numpy as np
import cupy as cp
from .bfph import BackflowPH, ok_from_W, child_eloc, one_hop_children


def x_to_codes(X, L):
    X = np.asarray(X).reshape(-1, 2 * L)
    dn, up = X[:, :L] > 0, X[:, L:] > 0
    return np.select([up & dn, ~up & ~dn, up & ~dn], [1, -1, 2], 0).astype(np.int8)


def codes_to_x(C):
    C = np.asarray(C)
    up = (C == 1) | (C == 2)
    dn = (C == 1) | (C == 0)
    return np.concatenate([dn, up], axis=1).astype(np.int8)


def _key_seed(key):
    if hasattr(key, "dtype") and not isinstance(key, (np.ndarray, np.generic)):
        import jax                                      # only JAX arrays reach here
        if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):      # new-style typed JAX key
            key = jax.random.key_data(key)
    return zlib.crc32(np.ascontiguousarray(np.asarray(key)).tobytes())


_CLS = cp.RawKernel(r"""
extern "C" __global__ void cls_sums(const signed char *v, const int *cls, int L, int K, int B, long long *out) {
    extern __shared__ int acc[];
    const int w = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) acc[k] = 0;
    __syncthreads();
    const signed char *x = v + (size_t)w * L;
    for (int p = threadIdx.x; p < L * L; p += blockDim.x) {
        int pr = x[p / L] * x[p % L];
        if (pr) atomicAdd(&acc[cls[p]], pr);
    }
    __syncthreads();
    for (int k = threadIdx.x; k < K; k += blockDim.x) out[(size_t)w * K + k] = acc[k];
}
""", "cls_sums")
_CLS_G = cp.RawKernel(r"""
extern "C" __global__ void cls_sums_g(const signed char *v, const int *cls, int L, int K, int B,
                                      unsigned long long *out) {
    const int w = blockIdx.y;
    const signed char *x = v + (size_t)w * L;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < L * L; p += gridDim.x * blockDim.x) {
        int pr = x[p / L] * x[p % L];
        if (pr) atomicAdd(&out[(size_t)w * K + cls[p]], (unsigned long long)(long long)pr);
    }
}
""", "cls_sums_g")


def _class_sums(v, cls):
    """sum_{ij: cls[i,j]=k} v_i v_j for integer v (B, L) in {-1, 0, 1}: exact, (B, K) float64."""
    cls = cp.asarray(np.asarray(cls), dtype=cp.int32)
    B, L = v.shape
    K = int(cls.max()) + 1
    args = (cp.ascontiguousarray(v), cp.ascontiguousarray(cls), np.int32(L), np.int32(K), np.int32(B))
    if 4 * K <= 32 * 1024:
        out = cp.empty((B, K), cp.int64)
        _CLS((B,), (256,), args + (out,), shared_mem=4 * K)
    else:                                                 # many classes: global atomics
        out = cp.zeros((B, K), cp.uint64)
        _CLS_G((max(1, min(64, L * L // 256)), B), (256,), args + (out,))
        out = out.view(cp.int64)
    return out.astype(cp.float64)


class StripeKernel:
    def __init__(self, P, t=1.0, U=8.0, dtype="double", warps_per_block=8):
        self.L = L = int(P["L"])
        self.P = P
        nb = np.asarray(P["nb"])
        self.shell = np.asarray(P["shell"])
        self.dtype = dtype
        self._kw = dict(hn=nb, U=U, tamp=(-t, t), dtype=dtype, warps_per_block=warps_per_block)
        self._nb = nb
        self.m = None
        self._pkey = None
        self._keyless = np.random.default_rng()       # fresh streams on every keyless call
        self._X = None

    def _args(self, params):
        g = lambda k: np.asarray(params[k], np.float64)
        L = self.L
        u = g("u"); us = 0.5 * (u + u.T)
        a = dict(z=g("z"), lv=g("w"), lvz=u, hs=-us.sum(1))
        if "back_site" in params:
            a.update(back=g("back_site"), b4=g("b4_site" if "b4_site" in params else "b4"))
        else:
            a.update(back=g("back"), shs=self.shell)
        self._const = 0.5 * us.sum()
        return a

    def set_params(self, params):
        key = tuple((k, zlib.crc32(np.ascontiguousarray(np.asarray(v)).tobytes())) for k, v in sorted(params.items()))
        if key == self._pkey:
            return
        a = self._args(params)
        if self.m is None:
            self.m = BackflowPH(shn=self._nb, **a, **self._kw)
        else:
            self.m.set_params(**a)
        self._pkey = key
        self._X = None

    def _set_x(self, X):
        X = np.asarray(X)
        if self._X is not None and self._X.shape == X.shape and np.array_equal(self._X, X):
            return
        self.m.set_walkers(x_to_codes(X, self.L))
        self._X = X.copy()

    def eloc(self, params, X):
        self.set_params(params)
        self._set_x(X)
        return cp.asnumpy(self.m.local_energy()).astype(np.float64)

    def sample(self, params, X0, n_sweeps, key=None, refresh_every=None, n_samples=None, thin=1,
               on_sample=None, ok_kw=None, p_exchange=0.0):
        """Metropolis from X0 (B, 2L).  Returns X after n_sweeps sweeps, or with n_samples the chain states
        after n_sweeps of burn-in and then every `thin` sweeps, as one (n_samples, B, 2L) array (states are
        collected on the device).  p_exchange: probability that a proposal swaps the full occupations of two
        random sites (the verifier uses 0.25 / 0.5) instead of a nearest-neighbour hop.  With on_sample, on_sample(i, O) is called at every recorded state with
        O = self.ok(params, **ok_kw) of the current walkers (SR without rebuilding A).  W is refreshed from scratch every `refresh_every` sweeps (default: only
        at the end of each segment in fp64, every 4 sweeps in fp32) to bound round-off of rank-k updates."""
        self.set_params(params)
        self._set_x(X0)
        m = self.m
        gen = self._keyless if key is None else np.random.default_rng(_key_seed(key))
        r = gen.integers(1, 2**63, size=m.B, dtype=np.int64)
        m.rng = cp.asarray(r.view(np.uint64))
        m.nacc = cp.zeros(m.B, dtype=cp.int32)
        if refresh_every is None:
            refresh_every = 10**9 if self.dtype == "double" else 4
        self._since = 0

        def run(n):
            while n > 0:
                d = min(n, refresh_every - self._since)
                m.sweep(d * 2 * self.L, p_exchange=p_exchange)
                n -= d; self._since += d
                if self._since >= refresh_every:
                    m.refresh(); self._since = 0

        run(n_sweeps)
        total = n_sweeps
        if n_samples is None:
            m.refresh()
            out = codes_to_x(cp.asnumpy(m.codes))
            X = out
        else:
            traj = cp.empty((n_samples,) + m.codes.shape, dtype=cp.int8)
            for i in range(n_samples):
                if i:
                    run(thin); total += thin
                traj[i] = m.codes
                if on_sample is not None:
                    on_sample(i, self.ok(params, **(ok_kw or {})))
            m.refresh()
            C = cp.asnumpy(traj)
            out = codes_to_x(C.reshape(-1, self.L)).reshape(n_samples, m.B, 2 * self.L)
            X = out[-1]
        self.acceptance = float(m.nacc.sum()) / (m.B * max(total, 1) * 2 * self.L)
        self._X = X.copy()
        return out

    def ok(self, params, X=None, ok_dtype="float", wcls=None, ucls=None):
        """Per-sample log-derivatives O_k = d Re log psi / d params for the current walkers (or X, rebuilt
        from scratch), in the params pytree: z (B, 2L, L), w/u (B, L, L) or with wcls/ucls (L, L) int class
        maps the per-class sums (B, K), back (B, 2, 4) or back_site (B, L, 4, 3) + b4 / b4_site (B, L).
        CuPy arrays (jax.dlpack.from_dlpack for zero-copy).  ok_dtype='float' does Ainv = z^+ W in fp32."""
        self.set_params(params)
        if X is not None:
            self._set_x(X)
        elif self._X is None:                             # params changed since W was built
            self.m.refresh()
            self._X = codes_to_x(cp.asnumpy(self.m.codes))
        m, L = self.m, self.L
        if getattr(self, "_zpinv_key", None) != self._pkey:
            z = cp.asarray(np.asarray(params["z"], np.float64))
            self._zpinv = cp.ascontiguousarray(cp.linalg.solve(z.T @ z, z.T))
            self._zpinv_key = self._pkey
        dz, dbs, db4 = ok_from_W(m, self._zpinv, ok_dtype)
        c = m.codes
        up = ((c == 1) | (c == 2)).astype(cp.float64)
        ho = ((c == -1) | (c == 2)).astype(cp.float64)
        q, s = up - ho, up + ho - 1
        out = {"z": dz.astype(cp.float64, copy=False)}
        for name, v, cls in (("w", q, wcls), ("u", s, ucls)):
            if cls is None:
                out[name] = 0.5 * v[:, :, None] * v[:, None, :]
            else:
                out[name] = 0.5 * _class_sums(v.astype(cp.int8), cls)
        if "back_site" in params:
            out["back_site"] = dbs
            out["b4_site" if "b4_site" in params else "b4"] = db4
            if "back" in params:                          # unused when back_site is given
                out["back"] = cp.zeros((m.B,) + np.shape(params["back"]))
        else:
            sh = np.asarray(self.shell)
            db = cp.zeros((m.B, 2, 4))
            for ii in range(2):
                db[:, ii, :3] = dbs[:, :, sh == ii, :].sum(axis=(1, 2))
            db[:, 0, 3] = db4.sum(1)
            out["back"] = db
        return out

    def eloc_lanczos(self, params, X, alpha):
        """Local energy of the one-Lanczos-step state psi_LS(x) = psi(x) (1 + alpha E_loc(x)) (fp64):
        E_LS(x) = [E_loc(x) + alpha (H_xx E_loc(x) + sum_x' H_xx' psi(x')/psi(x) E_loc(x'))] / (1 + alpha E_loc(x)),
        every E_loc(x') from the walkers' W.  alpha scalar or (n_alpha,).  Returns (E_LS (B,) or (n_alpha, B),
        E_loc (B,), the alpha-independent pieces (H_xx E_loc + sum H_xx' r E_loc(x')) (B,))."""
        assert self.dtype == "double"
        self.set_params(params)
        self._set_x(X)
        m = self.m
        e0 = m.local_energy()
        pidx, cc, s, jw = one_hop_children(m)
        _, _, he, st = child_eloc(m, pidx, cc)
        if len(st) and int(st.min()) < 0:
            raise RuntimeError("child E_loc: too many changed rows (raise KMAX)")
        tamp = cp.where(s == 0, m.tamp[0], m.tamp[1]) * jw
        D = (m.codes == 1).sum(1)
        g = cp.zeros(m.B, cp.float64)
        cp.add.at(g, pidx, tamp * he)
        g += m.U * D * e0
        e0, g = cp.asnumpy(e0).astype(np.float64), cp.asnumpy(g)
        a = np.asarray(alpha, np.float64)[..., None]
        els = (e0 + a * g) / (1 + a * e0)
        return els, e0, g

    def eloc_classes(self, params, X=None, cls=None, children=True):
        """Class-resolved local energies for the local-operator step psi_c = (c0 + sum_k c_k O_k) psi, O_k = the sum of
        the H terms in class k (cls = (hcls (2*L*NH,), ucls (L,), KC), see `local_op_classes`).  Returns host arrays
        e (B, KC + 1) and, with children, g (B, KC + 1): column 0 is the identity (e = 1, g = E_loc), column k+1 is
        e_k(x) = (O_k psi)(x)/psi(x) and g_k(x) = (H O_k psi)(x)/psi(x) = H_xx e_k(x) + sum_x' H_xx' psi(x')/psi(x) e_k(x').
        Then psi_c(x)/psi(x) = c.e(x) and E_loc[psi_c](x) = c.g(x) / c.e(x).  X=None: the current walkers."""
        assert self.dtype == "double"
        self.set_params(params)
        if X is not None:
            self._set_x(X)
        m, L = self.m, self.L
        hcls, ucls, KC = cp.asarray(cls[0], cp.int32), cp.asarray(cls[1], cp.int32), int(cls[2])
        e0, rt = m.local_energy(ratios=True)
        NH = m.NH
        s = cp.arange(2 * L * NH) // (L * NH)
        tam = cp.where(s == 0, m.tamp[0], m.tamp[1])
        dbl = (m.codes == 1).astype(cp.float64)
        e = cp.zeros((m.B, KC + 1), cp.float64)
        e[:, 0] = 1.0
        ek = cp.zeros((KC, m.B), cp.float64)
        cp.add.at(ek, hcls, (rt * tam).T)
        cp.add.at(ek, ucls, m.U * dbl.T)
        e[:, 1:] = ek.T
        if not children:
            return cp.asnumpy(e)
        pidx, cc, sp, jw = one_hop_children(m)
        _, _, _, st, hek = child_eloc(m, pidx, cc, cls=(hcls, ucls, KC))
        if len(st) and int(st.min()) < 0:
            raise RuntimeError("child E_loc: too many changed rows (raise KMAX)")
        tamp = cp.where(sp == 0, m.tamp[0], m.tamp[1]) * jw
        D = dbl.sum(1)
        g = cp.zeros((m.B, KC + 1), cp.float64)
        g[:, 0] = e0
        gk = cp.zeros((m.B, KC), cp.float64)
        cp.add.at(gk, pidx, tamp[:, None] * hek)
        g[:, 1:] = gk + m.U * D[:, None] * e[:, 1:]
        return cp.asnumpy(e), cp.asnumpy(g)

    def logpsi(self, params, X):
        self.set_params(params)
        self._set_x(X)
        m = self.m
        lp, _ = m.logpsi()
        sg = m.occ_sign()
        hole = cp.asarray(np.asarray(X)[:, :self.L] == 0)
        par = (hole * cp.arange(self.L)).sum(1) % 2
        ph = cp.where(sg < 0, 1, 0) + par
        return cp.asnumpy(lp + self._const) + 1j * np.pi * (cp.asnumpy(ph) % 2)


def local_op_classes(nb, lx, ly, period=None, spin=False, xpar=False):
    """Classes of the Hubbard terms on an lx x ly torus (site i = x*ly + y, hop list nb (L, NH)): hops by bond direction
    (along x / along y) and the bond's y position mod `period` (default ly), U n_up n_dn by y mod period.  spin=True
    splits hops by species, xpar=True by the bond's x parity.  Returns (hcls (2*L*NH,), ucls (L,), KC, names)."""
    nb = np.asarray(nb)
    L, NH = nb.shape
    per = period or ly
    keys, hc = {}, np.zeros(2 * L * NH, np.int32)

    def cid(k):
        return keys.setdefault(k, len(keys))
    for s in range(2):
        for a in range(L):
            for d in range(NH):
                b = nb[a, d]
                xa, ya, xb, yb = a // ly, a % ly, b // ly, b % ly
                if xa == xb:
                    dr, y0 = "y", (ya if (yb - ya) % ly == 1 else yb)
                    x0 = xa
                else:
                    dr, y0 = "x", ya
                    x0 = xa if (xb - xa) % lx == 1 else xb
                k = ("t", dr, y0 % per) + ((s,) if spin else ()) + ((x0 % 2,) if xpar else ())
                hc[s * L * NH + a * NH + d] = cid(k)
    uc = np.array([cid(("U", (i % ly) % per)) for i in range(L)], np.int32)
    names = sorted(keys, key=keys.get)
    return hc, uc, len(keys), names
