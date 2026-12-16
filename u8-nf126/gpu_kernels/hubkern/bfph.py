"""GPU local energy for the particle-hole backflow Slater-Jastrow state (VarBench 6x48 stripe state).

See bfph.cu for the wavefunction.  Per walker the code keeps W = z Ainv (2L x L) so that every
hop ratio is a k x k determinant (k = number of rows the hop changes, <= 20 with 2+2 shells).
"""
import os
import numpy as np
import cupy as cp

_SRC = open(os.path.join(os.path.dirname(__file__), "bfph.cu")).read()
_MODULES = {}


def module(real="double", nsh=4, kmax=24):
    key = (real, nsh, kmax)
    if key not in _MODULES:
        _MODULES[key] = cp.RawModule(code=_SRC, options=("-std=c++14", f"-DREAL={real}", f"-DNSH={nsh}",
                                                         f"-DKMAX={kmax}"))
    return _MODULES[key]


def ph_codes(nup, nho):
    """codes from (L,) 0/1 up and hole occupations: 1 doublon, -1 empty, 2 up+hole, 0 none."""
    nup = np.asarray(nup, int); nho = np.asarray(nho, int)
    return np.select([(nup == 1) & (nho == 0), (nup == 0) & (nho == 1), (nup == 1) & (nho == 1)],
                     [1, -1, 2], 0).astype(np.int8)


class BackflowPH:
    """psi(c) = det A(c) * exp(1/2 m.lv.m + hm.m + 1/2 s.lvz.s + hs.s), m = n_up - n_hole, s = n_up + n_hole.

    z      : (2L, L) orbitals (rows i: up at site i, rows L+i: hole at site i)
    shn    : (L, nsh) backflow neighbour slots
    back   : either (2, 4) Fortran back[shell, type] (needs shs, the (nsh,) shell of each slot), or
             bsite (L, nsh, 3) per (row site, slot) b1..b3, with b4 (L,) per site.
    hn     : (L, NH) hopping neighbours (each directed hop counted once per site)
    hopsign: backflow sign of species (up, hole); tamp: kinetic amplitude of an up hop / a hole hop.
    lv, lvz are symmetrised; hm, hs are optional linear fields.
    """

    def __init__(self, z, shn, back, hn, lv, lvz, U, shs=None, b4=None, hm=None, hs=None,
                 hopsign=(1.0, -1.0), tamp=(-1.0, 1.0), dtype="double", warps_per_block=8):
        self.L = L = z.shape[1]
        assert z.shape == (2 * L, L)
        self.real = dtype
        self.rdt = np.float64 if dtype == "double" else np.float32
        self.nsh = shn.shape[1]
        self.mod = module(dtype, self.nsh)
        self.shn = cp.asarray(np.ascontiguousarray(shn), dtype=cp.int32)
        self.shs = cp.zeros(self.nsh, dtype=cp.int32)
        self.hn = cp.asarray(np.ascontiguousarray(hn), dtype=cp.int32)
        self.NH = hn.shape[1]
        self.U = U
        self.tamp = tamp
        self.hopsign = hopsign
        self.wpb = warps_per_block
        self.set_params(z, back, lv, lvz, shs=shs, b4=b4, hm=hm, hs=hs)

    def set_params(self, z, back, lv, lvz, shs=None, b4=None, hm=None, hs=None):
        """New variational parameters (walkers must be refreshed afterwards)."""
        L, nsh, R = self.L, self.nsh, self.rdt
        back = np.asarray(back, np.float64)
        if back.shape == (2, 4):
            shs = np.asarray(shs)
            bsite = np.broadcast_to(back[shs, :3][None], (L, nsh, 3))
            b4 = np.full(L, back[0, 3])
        else:
            bsite = back
            b4 = np.asarray(b4, np.float64)
        assert bsite.shape == (L, nsh, 3) and b4.shape == (L,)
        self.b = cp.asarray(np.concatenate([bsite.ravel(), b4, np.asarray(self.hopsign, np.float64)]), dtype=R)
        self.z = cp.asarray(np.ascontiguousarray(z), dtype=R)
        lv = np.asarray(lv, np.float64); lvz = np.asarray(lvz, np.float64)
        self.lv = cp.asarray(0.5 * (lv + lv.T), dtype=R)
        self.lvz = cp.asarray(0.5 * (lvz + lvz.T), dtype=R)
        self.hm = cp.asarray(np.zeros(L) if hm is None else hm, dtype=R)
        self.hs = cp.asarray(np.zeros(L) if hs is None else hs, dtype=R)

    # ------------------------------------------------------------------ walkers
    def set_walkers(self, codes):
        """codes: (B, L) int8.  Labels: ups by site then holes by site (so labelled det = ordered det)."""
        codes = np.asarray(codes, np.int8)
        B, L = codes.shape
        self.B = B
        up = (codes == 1) | (codes == 2)
        ho = (codes == -1) | (codes == 2)
        assert np.all(up.sum(1) + ho.sum(1) == L), "need L particles (Nup + Nholes = L)"
        lab = np.full((B, 2, L), -1, np.int16)
        for w in range(B):
            iu = np.nonzero(up[w])[0]; ih = np.nonzero(ho[w])[0]
            lab[w, 0, iu] = np.arange(len(iu))
            lab[w, 1, ih] = len(iu) + np.arange(len(ih))
        self.codes = cp.asarray(codes)
        self.lab = cp.asarray(lab)
        self.refresh()

    def refresh(self):
        """Recompute A, log|det|, sign, W = z Ainv and the Jastrow fields from scratch."""
        B, L = self.B, self.L
        A = cp.empty((B, L, L), dtype=self.rdt)
        self.mod.get_function("bf_build")((B,), (32, 8), (self.z, self.shn, self.shs, self.b, np.int32(L),
                                                         self.codes, self.lab, A))
        sgn, la = cp.linalg.slogdet(A.astype(cp.float64))
        Ainv = cp.linalg.inv(A)
        self.W = cp.ascontiguousarray(cp.matmul(self.z[None], Ainv))
        c = self.codes.astype(self.rdt)
        m = (c == 1).astype(self.rdt) - (c == -1).astype(self.rdt)
        s = cp.where(c == 2, 2.0, cp.where(c == 0, 0.0, 1.0)).astype(self.rdt)
        self.F = cp.ascontiguousarray(cp.concatenate([m @ self.lv + self.hm, s @ self.lvz + self.hs], axis=1))
        self.logdet, self.sign = la, sgn
        return A

    # ------------------------------------------------------------------ local energy
    def _smem(self):
        L, nw = self.L, self.wpb
        es = 8 if self.real == "double" else 4
        KMAX, nsh = 24, self.nsh
        hop = es * (KMAX * KMAX + KMAX * (nsh + 1)) + 4 * 3 * KMAX
        hop = (hop + 15) & ~15
        return nw * hop + es * (2 * L + nw) + ((L + 15) & ~15) + 2 * 2 * L + 16

    def local_energy(self, ratios=False):
        B, L = self.B, self.L
        el = cp.empty(B, dtype=self.rdt)
        rt = cp.zeros((B, 2 * L * self.NH), dtype=self.rdt) if ratios else None
        f = self.mod.get_function("bf_eloc")
        while self._smem() > 64 * 1024 and self.wpb > 1:
            self.wpb //= 2
        smem = self._smem()
        if smem > 48 * 1024:
            f.max_dynamic_shared_size_bytes = smem
        R = self.rdt
        f((B,), (32 * self.wpb,), (self.z, self.shn, self.shs, self.hn, np.int32(self.NH), self.b, self.lv,
                                   self.lvz, R(self.tamp[0]), R(self.tamp[1]), R(self.U), np.int32(L),
                                   self.codes, self.lab, self.W, self.F, el, rt if ratios else np.uint64(0)),
          shared_mem=smem)
        return (el, rt) if ratios else el


def from_varbench_tables(T, dtype="double", **kw):
    """Build a BackflowPH from the dict returned by ref.load_tables (Fortran dump of Main_stripes_wf)."""
    L = T["L"]
    nb = [T["ivicnb"][:, :T["indtnb"][ii], ii] - 1 for ii in range(2)]
    shn = np.concatenate(nb, axis=1)
    shs = np.concatenate([np.full(nb[ii].shape[1], ii) for ii in range(2)])
    fwd = T["ivic"][:, :2] - 1                      # +x, +y neighbours (t3 = t4 = 0)
    bwd = np.empty_like(fwd)
    for d in range(2):
        bwd[fwd[:, d], d] = np.arange(L)
    hn = np.concatenate([fwd, bwd], axis=1)
    t = T["t"][0]
    return BackflowPH(T["z"], shn, T["back"], hn, T["lv"], T["lvz"], T["U"], shs=shs, tamp=(-t, t), dtype=dtype, **kw)


def _sweep(self, nsteps, threads=256, p_exchange=0.0):
    """Metropolis: nsteps proposals per walker (random species/site/direction; infeasible ones rejected), each one
    with probability p_exchange instead a swap of the full occupations of two random sites."""
    B, L = self.B, self.L
    KMAX = 24
    if getattr(self, "rng", None) is None or self.rng.shape[0] != B:
        r = np.random.default_rng(getattr(self, "seed", 0)).integers(1, 2**63, size=B, dtype=np.int64)
        self.rng = cp.asarray(r.view(np.uint64))
        self.nacc = cp.zeros(B, dtype=cp.int32)
    if getattr(self, "scratch", None) is None or self.scratch.shape[0] != B or self.scratch.dtype != self.rdt:
        self.scratch = cp.empty((B, 2 * KMAX * L + 2 * L * KMAX), dtype=self.rdt)
    es = 8 if self.real == "double" else 4
    hop = es * (KMAX * KMAX + KMAX * (self.nsh + 1)) + 4 * 3 * KMAX
    hop = (hop + 15) & ~15
    smem = hop + es * (KMAX * KMAX + 2 * KMAX * KMAX + 2 * L) + ((L + 15) & ~15) + 4 * L + 4 * (3 + 6 * _CMAX) + 16
    f = self.mod.get_function("bf_sweep")
    if smem > 48 * 1024:
        f.max_dynamic_shared_size_bytes = smem
    self.logdet = cp.ascontiguousarray(self.logdet, dtype=cp.float64)
    self.sign = cp.ascontiguousarray(self.sign, dtype=cp.float64)
    f((B,), (threads,), (self.shn, self.shs, self.hn, np.int32(self.NH), self.b, self.lv, self.lvz,
                         np.int32(L), self.codes, self.lab, self.W, self.F, self.logdet, self.sign, self.rng,
                         np.int32(nsteps), self.nacc, self.scratch, np.float64(p_exchange)), shared_mem=smem)
    return self


def _logpsi(self):
    """log|psi| and sign of the labelled determinant (times exp of the Jastrow)."""
    c = self.codes.astype(self.rdt)
    m = (c == 1).astype(self.rdt) - (c == -1).astype(self.rdt)
    s = cp.where(c == 2, 2.0, cp.where(c == 0, 0.0, 1.0)).astype(self.rdt)
    L = self.L
    lj = 0.5 * cp.einsum("bi,bi->b", m, self.F[:, :L] + self.hm) + 0.5 * cp.einsum("bi,bi->b", s, self.F[:, L:] + self.hs)
    return self.logdet + lj.astype(cp.float64), self.sign


def _occ_sign(self):
    """sign of psi in the ordered (ups by site, then holes by site) basis: labelled sign * label parity."""
    lab = cp.asnumpy(self.lab).astype(np.int64)
    par = np.zeros(self.B, np.int64)
    for w in range(self.B):
        order = np.concatenate([lab[w, 0][lab[w, 0] >= 0], lab[w, 1][lab[w, 1] >= 0]])
        # parity of permutation 'order' via cycle count
        seen = np.zeros(len(order), bool); cyc = 0
        for i in range(len(order)):
            if not seen[i]:
                cyc += 1; j = i
                while not seen[j]:
                    seen[j] = True; j = order[j]
        par[w] = (len(order) - cyc) & 1
    return cp.asarray(np.where(par == 1, -1.0, 1.0)) * self.sign


BackflowPH.sweep = _sweep
BackflowPH.logpsi = _logpsi
BackflowPH.occ_sign = _occ_sign


def ok_from_W(m, zpinv, ok_dtype="float"):
    """Per-walker log-derivatives of log|det A| for the current walkers of BackflowPH m, from m.W.
    Ainv = zpinv W (zpinv = left inverse of z).  Returns (dz (B, 2L, L), dback_site (B, L, NSH, 3), db4 (B, L))."""
    B, L = m.B, m.L
    gd = cp.float32 if ok_dtype == "float" else cp.float64
    AT = cp.matmul(m.W.astype(gd).transpose(0, 2, 1), zpinv.astype(gd).T)        # (B, L, L) = Ainv^T
    AT = cp.ascontiguousarray(AT.astype(m.rdt))
    dz = cp.empty((B, 2 * L, L), m.rdt)
    dbs = cp.zeros((B, L, m.nsh, 3), cp.float64)
    db4 = cp.zeros((B, L), cp.float64)
    nw = 8
    nwarp = B * 2 * L
    m.mod.get_function("bf_ok")(((nwarp + nw - 1) // nw,), (32 * nw,),
                                (m.shn, m.b, np.int32(L), m.codes, m.lab, m.W, AT, np.int32(B), dz, dbs, db4))
    return dz, dbs, db4


_KMAX2, _CMAX = 40, 8


def child_eloc(m, pidx, ccodes, warps=2, cls=None):
    """E_loc of child configurations ccodes (N, L) int8 of the current walkers pidx (N,) of BackflowPH m (fp64),
    from the walkers' W (no rebuild).  Returns (E_loc (N,), r (N,), he (N,), status (N,)) with r = psi(child)/psi(parent)
    in the ordered (occupation) basis and he = r * E_loc(child), finite also when psi(child) = 0.
    cls = (hcls (2*L*NH,) int, ucls (L,) int, KC): also return hek (N, KC), r * the class-resolved E_loc(child)
    (hop (s, a, d) of the child counted in class hcls[s*L*NH + a*NH + d], U n_up n_dn at site j in ucls[j])."""
    assert m.rdt == np.float64
    mod = module("double", m.nsh, _KMAX2)
    N, L = ccodes.shape[0], m.L
    hop = 8 * (_KMAX2 * _KMAX2 + _KMAX2 * (m.nsh + 1)) + 4 * 3 * _KMAX2
    hb = (hop + 2 * 4 * (1 + 2 * _CMAX + 2 + 4 * _CMAX) + 15) & ~15
    e = cp.empty(N, cp.float64); r = cp.empty(N, cp.float64); he = cp.empty(N, cp.float64)
    st = cp.zeros(N, cp.int32)
    if cls is not None:
        hcls, ucls, KC = cp.asarray(cls[0], cp.int32), cp.asarray(cls[1], cp.int32), int(cls[2])
        hek = cp.zeros((N, KC), cp.float64)
        extra = (hcls, ucls, np.int32(KC), hek)
    else:
        extra = (np.uint64(0), np.uint64(0), np.int32(0), np.uint64(0))
    if N:
        f = mod.get_function("bf_child_eloc")
        f(((N + warps - 1) // warps,), (32 * warps,),
          (m.shn, m.hn, np.int32(m.NH), m.b, m.lv, m.lvz, np.float64(m.tamp[0]), np.float64(m.tamp[1]),
           np.float64(m.U), np.int32(L), m.codes, m.lab, m.W, m.F, cp.asarray(pidx, cp.int32),
           cp.ascontiguousarray(cp.asarray(ccodes, cp.int8)), np.int32(N), e, r, he, st) + extra,
          shared_mem=warps * hb)
    return (e, r, he, st, extra[3]) if cls is not None else (e, r, he, st)


def child_eloc_split(m, pidx, ccodes, warps=2, target_warps=4096, smax=32):
    """child_eloc with each child's hop sum split over S warps (S chosen so small batches still fill the GPU);
    partial sums are reduced in a fixed order, so results are deterministic."""
    assert m.rdt == np.float64
    N, L = ccodes.shape[0], m.L
    S = int(max(1, min(smax, -(-target_warps // max(N, 1)))))
    if S == 1:
        return child_eloc(m, pidx, ccodes, warps=2)
    mod = module("double", m.nsh, _KMAX2)
    hop = 8 * (_KMAX2 * _KMAX2 + _KMAX2 * (m.nsh + 1)) + 4 * 3 * _KMAX2
    hb = (hop + 2 * 4 * (1 + 2 * _CMAX + 2 + 4 * _CMAX) + 15) & ~15
    part = cp.zeros((N, S), cp.float64); r = cp.empty(N, cp.float64); D = cp.zeros(N, cp.int32)
    st = cp.zeros((N, S), cp.int32)
    if N:
        f = mod.get_function("bf_child_eloc_part")
        nw = N * S
        f(((nw + warps - 1) // warps,), (32 * warps,),
          (m.shn, m.hn, np.int32(m.NH), m.b, m.lv, m.lvz, np.float64(m.tamp[0]), np.float64(m.tamp[1]),
           np.float64(m.U), np.int32(L), m.codes, m.lab, m.W, m.F, cp.asarray(pidx, cp.int32),
           cp.ascontiguousarray(cp.asarray(ccodes, cp.int8)), np.int32(N), np.int32(S), part, r, D, st),
          shared_mem=warps * hb)
    e = part.sum(1)
    st = st.min(1)
    UD = float(m.U) * D
    return e / r + UD, r, e + UD * r, st


def one_hop_children(m):
    """All one-hop children of the current walkers: (pidx (N,), codes (N, L) int8, species s (N,), JW sign (N,))
    with JW = (-1)^(# same-species particles strictly between the hop's endpoints)."""
    B, L, NH = m.B, m.L, m.NH
    c = m.codes.astype(cp.int32)
    up = (c == 1) | (c == 2); ho = (c == -1) | (c == 2)
    occ = cp.stack([up, ho], 1)                                   # (B, 2, L)
    hn = m.hn                                                     # (L, NH)
    a = cp.repeat(cp.arange(L), NH); bt = hn.ravel()
    ok = bt >= 0
    a, bt = a[ok], bt[ok]
    valid = occ[:, :, a] & ~occ[:, :, bt]                         # (B, 2, H)
    w, s, h = cp.nonzero(valid)
    oc = occ[w].copy()                                            # (N, 2, L)
    n = cp.arange(len(w))
    oc[n, s, a[h]] = False
    oc[n, s, bt[h]] = True
    u, o = oc[:, 0], oc[:, 1]
    codes = cp.where(u & o, 2, cp.where(u, 1, cp.where(o, -1, 0))).astype(cp.int8)
    cs = cp.cumsum(occ.astype(cp.int32), axis=2)                  # (B, 2, L) inclusive
    lo, hi = cp.minimum(a[h], bt[h]), cp.maximum(a[h], bt[h])
    nbt = cs[w, s, hi - 1] - cs[w, s, lo]
    return w.astype(cp.int32), codes, s, 1 - 2 * (nbt % 2)


def child_eloc_mat(m, pidx, ccodes, chunk=2048):
    """child_eloc by materialising each child's W' (rank-k Woodbury from the parent's W, bf_child_mat) and running
    the one-hop bf_eloc on it, plus bf_child for r = psi(child)/psi(parent).  Same returns as child_eloc."""
    assert m.rdt == np.float64
    N, L = ccodes.shape[0], m.L
    ccodes = cp.ascontiguousarray(cp.asarray(ccodes, cp.int8))
    pidx = cp.asarray(pidx, cp.int32)
    e = cp.zeros(N, cp.float64); r = cp.zeros(N, cp.float64); st = cp.full(N, -1, cp.int32)
    if not N:
        return e, r, e.copy(), st
    mod = module("double", m.nsh, _KMAX2)
    KMAX = _KMAX2
    es = 8
    hb = (es * (KMAX * KMAX + KMAX * (m.nsh + 1)) + 4 * 3 * KMAX + 4 * (1 + 2 * _CMAX + 2 + 4 * _CMAX) + 15) & ~15
    msmem = hb + es * 3 * KMAX * KMAX
    fm = mod.get_function("bf_child_mat")
    if msmem > 48 * 1024:
        fm.max_dynamic_shared_size_bytes = msmem
    n0 = min(N, chunk)
    DC = cp.empty((n0, L), cp.int8); DL = cp.empty((n0, 2 * L), cp.int16)
    DW = cp.empty((n0, 2 * L, L), cp.float64); DF = cp.empty((n0, 2 * L), cp.float64)
    scr = cp.empty((n0, 2 * KMAX * L + 2 * L * KMAX), cp.float64)
    dl = cp.empty(N, cp.float64); sg = cp.empty(N, cp.float64); stc = cp.zeros(N, cp.int32)
    fc = mod.get_function("bf_child")
    hc = (es * (KMAX * KMAX + KMAX * (m.nsh + 1)) + 4 * 3 * KMAX + 4 * (1 + 2 * _CMAX + 2 + 4 * _CMAX) + 15) & ~15
    fc(((N + 1) // 2,), (64,), (m.shn, m.b, m.lv, m.lvz, np.int32(L), m.codes, m.lab, m.W, m.F, pidx, ccodes,
                                np.int32(N), dl, sg, stc), shared_mem=2 * hc)
    fe = m.mod.get_function("bf_eloc")
    while m._smem() > 64 * 1024 and m.wpb > 1:
        m.wpb //= 2
    esm = m._smem()
    if esm > 48 * 1024:
        fe.max_dynamic_shared_size_bytes = esm
    for a in range(0, N, n0):
        n = min(n0, N - a)
        sm = cp.zeros(n, cp.int32)
        fm((n,), (256,), (m.shn, m.b, m.lv, m.lvz, np.int32(L), m.codes, m.lab, m.W, m.F, pidx[a:a + n],
                          DC, DL, DW, DF, ccodes[a:a + n], np.int32(n), sm, scr), shared_mem=msmem)
        el = cp.empty(n, cp.float64)
        fe((n,), (32 * m.wpb,), (m.z, m.shn, m.shs, m.hn, np.int32(m.NH), m.b, m.lv, m.lvz, np.float64(m.tamp[0]),
                                 np.float64(m.tamp[1]), np.float64(m.U), np.int32(L), DC, DL, DW, DF, el,
                                 np.uint64(0)), shared_mem=esm)
        e[a:a + n] = el
        st[a:a + n] = cp.where((sm >= 0) & (sm <= 32) & (stc[a:a + n] >= 0), 0, -1)   # warp_inv: k <= 32
    r = sg * cp.exp(dl)
    return e, r, r * e, st
