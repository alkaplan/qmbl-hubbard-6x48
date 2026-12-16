"""Verifier-facing log psi of the one-Lanczos-step state psi_LS(x) = psi(x) (1 + alpha E_loc(x)).

log psi_LS(x) = log psi(x) + log|1 + alpha E_loc(x)| (+ i pi where 1 + alpha E_loc < 0).  log psi comes from
CachedLogpsi; E_loc(x) of every query is taken from the nearest cached slot's W by bf_child_eloc (the query may
differ from the slot by up to ~two hops' worth of rows), falling back to a from-scratch build when no slot is close.

    f = LSLogpsi(K, params, alpha)      # K: fp64 StripeKernel
    lp = f(X)                           # (N,) complex
"""
import copy
import numpy as np
import cupy as cp
from .bfph import child_eloc, child_eloc_split
from .stripe import x_to_codes
from .vcache import CachedLogpsi


class LSLogpsi:
    def __init__(self, K, params, alpha, emax=1 << 21, dmax_e=8, commit_max=256, **kw):
        kw.setdefault("capacity", 2048)
        assert K.dtype == "double"
        self.c = CachedLogpsi(K, params, **kw)
        self.alpha = float(alpha)
        self.cls = None
        self.L = K.L
        self.ecache, self.emax = {}, emax
        self.lcache, self.dmax_e, self.commit_max = {}, dmax_e, commit_max
        self.stats = dict(eloc=0, eloc_hits=0, eloc_scratch=0, calls=0, queries=0, fast=0, slow=0, scratch=0)

    def _slots(self):
        c = self.c
        v = copy.copy(c.m)
        v.codes, v.lab, v.W, v.F = c.SC, c.SL, c.SW, c.SF
        return v

    def _child(self, par, codes):
        ev, _, _, st = child_eloc(self._slots(), par, codes)
        return ev, st

    def eloc(self, X):
        """E_loc (fp64) of configurations X (N, 2L)."""
        c, L = self.c, self.L
        X = np.ascontiguousarray(np.asarray(X).reshape(-1, 2 * L).astype(np.int8))
        keys = [x.tobytes() for x in X]
        e = np.empty(len(X))
        todo = {}
        for i, k in enumerate(keys):
            v = self.ecache.get(k)
            if v is None:
                todo.setdefault(k, []).append(i)
            else:
                e[i] = v
        self.stats["eloc"] += len(X)
        self.stats["eloc_hits"] += len(X) - sum(map(len, todo.values()))
        if not todo:
            return e
        uk = list(todo)
        Xu = np.stack([X[todo[k][0]] for k in uk])
        if c.nelec is None:
            c.nelec = int(Xu[0].sum())
        eu = np.full(len(uk), np.nan)
        if bool(c.s_valid.any()):
            ds = c._dist(cp.asarray(Xu, cp.float32), c.Sx)
            ds[:, ~c.s_valid] = 1e9
            par = cp.asnumpy(ds.argmin(1)); dm = cp.asnumpy(ds.min(1))
            near = np.nonzero(dm <= c.dmax)[0]
            if len(near):
                ev, st = self._child(par[near], cp.asarray(x_to_codes(Xu[near], L)))
                ev, st = cp.asnumpy(ev), cp.asnumpy(st)
                eu[near[st >= 0]] = ev[st >= 0]
        far = np.nonzero(np.isnan(eu))[0]
        step = max(c.cap // 4, 1)
        for j0 in range(0, len(far), step):
            j = far[j0: j0 + step]
            c.tick += 1
            sl = c._scratch(Xu[j], [x.tobytes() for x in Xu[j]])   # registered: later queries hit these slots
            ev, st = self._child(sl, c.SC[cp.asarray(sl)])
            eu[j] = cp.asnumpy(ev)
            self.stats["eloc_scratch"] += len(j)
        if len(self.ecache) + len(uk) > self.emax:
            self.ecache.clear()
        for j, k in enumerate(uk):
            self.ecache[k] = eu[j]
            for i in todo[k]:
                e[i] = eu[j]
        return e

    def _fast(self, Xu, idx, res, S, slots, valid, commit=None):
        """res[idx] from bf_child_eloc on the nearest of the candidate slots (rows S of Sx) within dmax_e."""
        c, L = self.c, self.L
        ds = c._dist(cp.asarray(Xu[idx], cp.float32), S)
        if valid is not None:
            ds[:, ~valid] = 1e9
        b = ds.argmin(1)
        dm = cp.asnumpy(ds[cp.arange(len(idx)), b]); b = cp.asnumpy(b)
        near = np.nonzero(dm <= self.dmax_e)[0]
        if not len(near):
            return
        j, P = idx[near], np.asarray(slots)[b[near]]
        c.s_tick[P] = c.tick
        ev, r, _, st = child_eloc_split(self._slots(), P, cp.asarray(x_to_codes(Xu[j], L)))
        ev, r, st = cp.asnumpy(ev), cp.asnumpy(r), cp.asnumpy(st)
        ok = (st >= 0) & (r != 0)
        j, P, ev, r = j[ok], P[ok], ev[ok], r[ok]
        sg = c.s_sg[P] * np.sign(r)
        par_h = ((Xu[j, :L] == 0) * np.arange(L)).sum(1) % 2
        w = 1 + self.alpha * ev
        lp = c.s_lp[P] + np.log(np.abs(r))
        res[j] = lp + np.log(np.abs(w)) + 1j * np.pi * (((sg < 0).astype(int) + par_h + (w < 0)) % 2)
        self.stats["fast"] += len(j)
        if commit is not None:                   # small batches (chain proposals): keep them as parents
            sel = np.nonzero((dm[near][ok] > 0) & (c.s_depth[P] < c.max_depth))[0]
            if len(sel):
                c.commit_children(P[sel], Xu[j[sel]], [commit[q] for q in j[sel]], lp[sel], sg[sel])

    def __call__(self, X):
        """log psi_LS of X (N, 2L).  Queries within `dmax_e` orbitals of a cached slot take log psi and E_loc from
        one bf_child_eloc call on the slot's W (r = psi(x)/psi(slot)); the rest go through CachedLogpsi + eloc."""
        c, L = self.c, self.L
        X = np.ascontiguousarray(np.asarray(X).reshape(-1, 2 * L).astype(np.int8))
        if c.nelec is None:
            c.nelec = int(X[0].sum())
        c.tick += 1
        keys = [x.tobytes() for x in X]
        out = np.empty(len(X), np.complex128)
        todo = {}
        lc = self.lcache
        for i, k in enumerate(keys):
            v = lc.get(k)
            if v is None:
                todo.setdefault(k, []).append(i)
            else:
                out[i] = v
        self.stats["calls"] += 1; self.stats["queries"] += len(X)
        if not todo:
            return out
        uk = list(todo)
        Xu = np.stack([X[todo[k][0]] for k in uk])
        res = np.full(len(uk), np.nan, np.complex128)
        if bool(c.s_valid.any()):
            self._fast(Xu, np.arange(len(uk)), res, c.Sx, np.arange(c.cap), c.s_valid,
                       commit=uk if len(uk) <= self.commit_max else None)
        for _ in range(4):                       # cover the rest with new scratch slots, then the same fast path
            far = np.nonzero(np.isnan(res))[0]
            if not len(far):
                break
            c.tick += 1
            Xd = cp.asarray(Xu[far], cp.float32)
            cen = far[c._cover(Xd, max(c.cap // 4, 1))]
            sl = c._scratch(Xu[cen], [uk[j] for j in cen])
            self.stats["scratch"] += len(sl)
            self._fast(Xu, far, res, c.Sx[cp.asarray(sl)], sl, None)
        far = np.nonzero(np.isnan(res))[0]
        if len(far):
            Xf = Xu[far]
            lp = c(Xf)
            w = 1 + self.alpha * self.eloc(Xf)
            res[far] = lp + np.log(np.abs(w)) + 1j * np.pi * (w < 0)
            self.stats["slow"] += len(far)
        if len(lc) + len(uk) > self.emax:
            lc.clear()
        for j, k in enumerate(uk):
            lc[k] = res[j]
            for i in todo[k]:
                out[i] = res[j]
        return out


class LocalOpLogpsi(LSLogpsi):
    """log psi_c of the learned local-operator step psi_c(x) = psi(x) (c0 + sum_k c_k e_k(x)), e_k = (O_k psi)/psi with
    O_k the H terms of class k (cls = (hcls, ucls, KC) from stripe.local_op_classes; c (KC + 1,), c[0] the identity).
    Same cost as LSLogpsi: one class-resolved bf_child_eloc per new configuration."""

    def __init__(self, K, params, c, cls, **kw):
        super().__init__(K, params, 0.0, **kw)
        self.coef = np.asarray(c, np.float64)
        self.cls = (cp.asarray(cls[0], cp.int32), cp.asarray(cls[1], cp.int32), int(cls[2]))
        assert len(self.coef) == self.cls[2] + 1
        self.ck = cp.asarray(self.coef[1:])

    def _child(self, par, codes):
        _, r, _, st, hek = child_eloc(self._slots(), par, codes, cls=self.cls)
        return self.coef[0] + (hek @ self.ck) / r, st

    def __call__(self, X):
        X = np.asarray(X)
        lp = self.c(X)
        w = self.eloc(X)
        return lp + np.log(np.abs(w)) + 1j * np.pi * (w < 0)
