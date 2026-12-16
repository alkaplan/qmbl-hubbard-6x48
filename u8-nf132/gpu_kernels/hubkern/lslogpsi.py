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
from .bfph import child_eloc
from .stripe import x_to_codes
from .vcache import CachedLogpsi


class LSLogpsi:
    def __init__(self, K, params, alpha, emax=1 << 21, **kw):
        assert K.dtype == "double"
        self.c = CachedLogpsi(K, params, **kw)
        self.alpha = float(alpha)
        self.cls = None
        self.L = K.L
        self.ecache, self.emax = {}, emax
        self.stats = dict(eloc=0, eloc_hits=0, eloc_scratch=0)

    def _slots(self):
        c = self.c
        v = copy.copy(c.m)
        v.codes, v.lab, v.W, v.F = c.SC, c.SL, c.SW, c.SF
        return v

    def _child(self, par, codes):
        ev, _, _, st = child_eloc(self._slots(), par, codes)
        return ev, st

    def eloc(self, X):
        """E_loc (fp64) of configurations X (N, 2L) (LocalOpLogpsi: the ratio psi_c / psi)."""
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

    def __call__(self, X):
        X = np.asarray(X)
        lp = self.c(X)
        w = 1 + self.alpha * self.eloc(X)
        return lp + np.log(np.abs(w)) + 1j * np.pi * (w < 0)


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
