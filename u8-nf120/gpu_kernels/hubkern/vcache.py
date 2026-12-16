"""Cached log psi for the verifier (NetKet Metropolis / generic E_loc via jax.pure_callback).

Every query x' is evaluated as a rank-k update of a cached parent within `dmax` changed orbitals:
log psi(x') = log psi(x) + log|det M| + dlogJ, with M built from the parent's W = z A^-1.  Queried
configurations are remembered (lazily: W is only built, by one Woodbury step, when a remembered
configuration later serves as a parent).  Parents are rebuilt from scratch after `max_depth` chained
Woodbury steps.  Configurations far from everything cached are rebuilt from scratch (greedy cover:
the configuration with the most unresolved neighbours first).

    f = CachedLogpsi(K, params)     # K: StripeKernel
    lp = f(X)                       # (N,) complex, == sjb.make_logpsi(P)(params, x)
"""
import copy
import numpy as np
import cupy as cp
from .bfph import _logpsi
from .stripe import x_to_codes

KMAX, CMAX = 24, 8


class CachedLogpsi:
    def __init__(self, K, params, capacity=512, max_depth=200, dmax=8, nvirt=8192, warps=4):
        K.set_params(params)
        self.K, self.m, self.const = K, copy.copy(K.m), K._const
        m = self.m
        self.L = L = K.L
        self.cap, self.max_depth, self.dmax, self.nvirt, self.warps = capacity, max_depth, dmax, nvirt, warps
        R = m.rdt
        self.SW = cp.empty((capacity, 2 * L, L), R)
        self.SC = cp.zeros((capacity, L), cp.int8)
        self.SL = cp.zeros((capacity, 2, L), cp.int16)
        self.SF = cp.zeros((capacity, 2 * L), R)
        self.Sx = cp.zeros((capacity, 2 * L), cp.float32)
        self.s_lp = np.zeros(capacity); self.s_sg = np.ones(capacity)
        self.s_depth = np.zeros(capacity, int); self.s_gen = np.zeros(capacity, int)
        self.s_tick = np.full(capacity, -1, int); self.s_key = [None] * capacity
        self.slot_of = {}
        self.Vx = cp.zeros((nvirt, 2 * L), cp.float32)
        self.v_key = [None] * nvirt; self.v_ptr = 0
        self.v_valid = cp.zeros(nvirt, bool); self.s_valid = cp.zeros(capacity, bool)
        self.virt = {}                       # key -> (row in Vx, parent slot, parent gen, lp, sg, depth, x)
        self.tick = 0
        self.nelec = None
        es = 8 if m.real == "double" else 4
        hop = es * (KMAX * KMAX + KMAX * (m.nsh + 1)) + 12 * KMAX
        self.hb = (hop + 4 * (1 + 2 * CMAX + 2 + 4 * CMAX) + 15) & ~15
        self.commit_smem = self.hb + es * 3 * KMAX * KMAX
        self.scratch = None
        self.stats = dict(calls=0, queries=0, hits=0, child=0, commit=0, scratch=0)

    # ------------------------------------------------------------------ slots
    def _alloc(self, n):
        free = np.nonzero(self.s_tick < self.tick)[0]
        if len(free) < n:
            raise RuntimeError("CachedLogpsi capacity too small for one batch")
        sl = free[np.argsort(self.s_tick[free], kind="stable")[:n]]
        for s in sl:
            if self.s_key[s] is not None:
                self.slot_of.pop(self.s_key[s], None)
            self.s_key[s] = None
            self.s_gen[s] += 1
        self.s_tick[sl] = self.tick
        self.s_valid[cp.asarray(sl)] = False
        return sl

    def _register(self, sl, keys, X):
        for s, k in zip(sl, keys):
            self.s_key[s] = k; self.slot_of[k] = s
        si = cp.asarray(sl)
        self.Sx[si] = cp.asarray(X, cp.float32)
        self.s_valid[si] = True

    def _scratch(self, X, keys):
        """Build slots for configurations X from scratch; returns slots."""
        m, L = self.m, self.L
        sl = self._alloc(len(X))
        m.set_walkers(x_to_codes(X, L))
        lp, sg = _logpsi(m)
        si = cp.asarray(sl)
        self.SW[si] = m.W; self.SC[si] = m.codes; self.SL[si] = m.lab; self.SF[si] = m.F
        self.s_lp[sl] = cp.asnumpy(lp) + self.const
        self.s_sg[sl] = cp.asnumpy(sg)
        self.s_depth[sl] = 0
        self._register(sl, keys, X)
        self.stats["scratch"] += len(X)
        return sl

    def _commit(self, keys):
        """Materialise remembered configurations (by Woodbury from their parent when still cached)."""
        L, m = self.L, self.m
        ok, bad = [], []
        for k in keys:
            row, p, gen, lp, sg, depth, x = self.virt[k]
            (ok if self.s_gen[p] == gen and self.s_key[p] is not None and depth <= self.max_depth else bad).append(k)
        out = {}
        if ok:
            P = np.array([self.virt[k][1] for k in ok])
            self.s_tick[P] = self.tick                 # keep parents
            Q = self._alloc(len(ok))
            X = np.stack([self.virt[k][6] for k in ok])
            cc = cp.asarray(x_to_codes(X, L))
            n = len(ok)
            if self.scratch is None or self.scratch.shape[0] < n:
                self.scratch = cp.empty((max(n, 64), 2 * KMAX * L + 2 * L * KMAX), m.rdt)
            st = cp.empty(n, cp.int32)
            f = m.mod.get_function("bf_child_commit")
            if self.commit_smem > 48 * 1024:
                f.max_dynamic_shared_size_bytes = self.commit_smem
            f((n,), (256,), (m.shn, m.b, m.lv, m.lvz, np.int32(L), self.SC, self.SL, self.SW, self.SF,
                             cp.asarray(P, cp.int32), cp.asarray(Q, cp.int32), cc, np.int32(n), st, self.scratch),
              shared_mem=self.commit_smem)
            st = cp.asnumpy(st)
            for j, k in enumerate(ok):
                if st[j] < 0:
                    bad.append(k); self.s_tick[Q[j]] = -1; continue
                _, p, _, lp, sg, depth, _ = self.virt[k]
                self.s_lp[Q[j]], self.s_sg[Q[j]], self.s_depth[Q[j]] = lp, sg, depth
                out[k] = Q[j]
            good = [j for j in range(n) if st[j] >= 0]
            self._register(Q[good], [ok[j] for j in good], X[good])
            self.stats["commit"] += len(good)
        if bad:
            X = np.stack([self.virt[k][6] for k in bad])
            for k, s in zip(bad, self._scratch(X, bad)):
                out[k] = s
        return out

    def commit_children(self, P, X, keys, lp, sg):
        """New slots for configurations X (n, 2L) by one Woodbury step from parent slots P (known lp, sg).
        Returns the slots (-1 where the update failed)."""
        L, m = self.L, self.m
        n = len(X)
        out = np.full(n, -1)
        if not n:
            return out
        self.s_tick[P] = self.tick
        Q = self._alloc(n)
        cc = cp.asarray(x_to_codes(X, L))
        if self.scratch is None or self.scratch.shape[0] < n:
            self.scratch = cp.empty((max(n, 64), 2 * KMAX * L + 2 * L * KMAX), m.rdt)
        st = cp.empty(n, cp.int32)
        f = m.mod.get_function("bf_child_commit")
        if self.commit_smem > 48 * 1024:
            f.max_dynamic_shared_size_bytes = self.commit_smem
        f((n,), (256,), (m.shn, m.b, m.lv, m.lvz, np.int32(L), self.SC, self.SL, self.SW, self.SF,
                         cp.asarray(P, cp.int32), cp.asarray(Q, cp.int32), cc, np.int32(n), st, self.scratch),
          shared_mem=self.commit_smem)
        st = cp.asnumpy(st)
        good = np.nonzero(st >= 0)[0]
        self.s_tick[Q[st < 0]] = -1
        Qg = Q[good]
        self.s_lp[Qg], self.s_sg[Qg] = lp[good], sg[good]
        self.s_depth[Qg] = self.s_depth[np.asarray(P)[good]] + 1
        self._register(Qg, [keys[j] for j in good], X[good])
        self.stats["commit"] += len(good)
        out[good] = Qg
        return out

    def _remember(self, key, x, p, lp, sg, depth):
        if key in self.virt:
            return
        row = self.v_ptr
        old = self.v_key[row]
        if old is not None:
            self.virt.pop(old, None)
        self.v_key[row] = key
        self.v_ptr = (row + 1) % self.nvirt
        self.virt[key] = (row, p, self.s_gen[p], lp, sg, depth, x)
        return row

    # ------------------------------------------------------------------ query
    def _dist(self, Xd, C):
        # number of differing orbitals (same particle numbers): 2 * (n - overlap)
        return 2 * (self.nelec - Xd @ C.T)

    def __call__(self, X):
        L = self.L
        X = np.ascontiguousarray(np.asarray(X).reshape(-1, 2 * L).astype(np.int8))
        if self.nelec is None:
            self.nelec = int(X[0].sum())
        self.tick += 1
        self.stats["calls"] += 1; self.stats["queries"] += len(X)
        keys = [x.tobytes() for x in X]
        lp = np.empty(len(X)); sg = np.empty(len(X))
        todo = {}
        for i, k in enumerate(keys):
            s = self.slot_of.get(k)
            if s is not None:
                lp[i], sg[i] = self.s_lp[s], self.s_sg[s]; self.s_tick[s] = self.tick
                continue
            v = self.virt.get(k)
            if v is not None:
                lp[i], sg[i] = v[3], v[4]
                continue
            todo.setdefault(k, []).append(i)
        self.stats["hits"] += len(X) - sum(len(v) for v in todo.values())
        while todo:
            self._resolve(todo, X, lp, sg)
        hole = (X[:, :L] == 0)
        par = (hole * np.arange(L)).sum(1) % 2
        return lp + 1j * np.pi * (((sg < 0).astype(int) + par) % 2)

    def _resolve(self, todo, X, lp, sg):
        L, m = self.L, self.m
        self.tick += 1                                     # earlier rounds' results are already copied out
        ukeys = list(todo)[: self.cap // 2 * 64]
        Xu = np.stack([X[todo[k][0]] for k in ukeys])
        Xd = cp.asarray(Xu, cp.float32)
        # nearest cached slot / remembered configuration
        ds = self._dist(Xd, self.Sx)
        ds[:, ~self.s_valid] = 1e9
        bs = cp.asnumpy(ds.argmin(1)); dsm = cp.asnumpy(ds.min(1))
        nv = len(self.virt)
        if nv:
            dv = self._dist(Xd, self.Vx)
            dv[:, ~self.v_valid] = 1e9
            bv = cp.asnumpy(dv.argmin(1)); dvm = cp.asnumpy(dv.min(1))
        else:
            dvm = np.full(len(ukeys), 1e9)
        use_v = (dvm <= self.dmax) & (dvm < dsm)          # the nearest parent keeps k small
        parent = np.where((dsm <= self.dmax) & ~use_v, bs, -1)
        # slot budget per round: cap/4 pinned parents, cap/8 commits (+ their parents), cap/4 centres
        dp = np.unique(parent[parent >= 0])
        if len(dp) > self.cap // 4:
            parent[(parent >= 0) & ~np.isin(parent, dp[: self.cap // 4])] = -3     # next round
        self.s_tick[parent[parent >= 0]] = self.tick     # pinned until evaluated
        if use_v.any():
            vkeys = sorted({self.v_key[bv[j]] for j in np.nonzero(use_v)[0]})
            vkeys = vkeys[: self.cap // 8]
            mp = self._commit(vkeys)
            for j in np.nonzero(use_v)[0]:
                s = mp.get(self.v_key[bv[j]])
                if s is not None:
                    parent[j] = s
        un = np.nonzero(parent == -1)[0]                  # -3: deferred to the next round
        if len(un):
            centers = self._cover(Xd[cp.asarray(un)], self.cap // 4)
            cidx = un[centers]
            sl = self._scratch(Xu[cidx], [ukeys[j] for j in cidx])
            for j, s in zip(cidx, sl):
                parent[j] = -2                             # exact
                for i in todo[ukeys[j]]:
                    lp[i], sg[i] = self.s_lp[s], self.s_sg[s]
            rest = np.setdiff1d(un, cidx)
            if len(rest):
                d = self._dist(Xd[cp.asarray(rest)], self.Sx[cp.asarray(sl)])
                b = cp.asnumpy(d.argmin(1)); dm = cp.asnumpy(d.min(1))
                parent[rest] = np.where(dm <= self.dmax, sl[b], -1)
        ch = np.nonzero(parent >= 0)[0]
        failed = []
        if len(ch):
            P = parent[ch]
            self.s_tick[P] = self.tick
            n = len(ch)
            cc = cp.asarray(x_to_codes(Xu[ch], L))
            dl = cp.empty(n, cp.float64); sgo = cp.empty(n, cp.float64); st = cp.empty(n, cp.int32)
            w = self.warps
            m.mod.get_function("bf_child")(((n + w - 1) // w,), (32 * w,),
                                           (m.shn, m.b, m.lv, m.lvz, np.int32(L), self.SC, self.SL, self.SW, self.SF,
                                            cp.asarray(P, cp.int32), cc, np.int32(n), dl, sgo, st),
                                           shared_mem=w * self.hb)
            dl, sgo, st = cp.asnumpy(dl), cp.asnumpy(sgo), cp.asnumpy(st)
            self.stats["child"] += n
            rows, src = [], []
            for j2, j in enumerate(ch):
                if st[j2] < 0:
                    failed.append(j); continue
                p = P[j2]
                l, s = self.s_lp[p] + dl[j2], self.s_sg[p] * sgo[j2]
                k = ukeys[j]
                row = self._remember(k, Xu[j], p, l, s, self.s_depth[p] + 1)
                if row is not None:
                    rows.append(row); src.append(j2)
                for i in todo[k]:
                    lp[i], sg[i] = l, s
            if rows:
                ri = cp.asarray(rows)
                self.Vx[ri] = Xd[cp.asarray(ch[src])]
                self.v_valid[ri] = True
        done = [j for j in range(len(ukeys)) if parent[j] == -2 or (parent[j] >= 0 and j not in failed)]
        failed = failed[: int((self.s_tick < self.tick).sum())]     # the rest wait for a later round
        if failed:
            sl = self._scratch(Xu[failed], [ukeys[j] for j in failed])
            for j, s in zip(failed, sl):
                for i in todo[ukeys[j]]:
                    lp[i], sg[i] = self.s_lp[s], self.s_sg[s]
        for j in done + failed:
            todo.pop(ukeys[j], None)

    def _cover(self, Xd, nmax):
        """Greedy cover of the rows of Xd by balls of radius dmax: indices of the centres (<= nmax)."""
        n = Xd.shape[0]
        A = self._dist(Xd, Xd) <= self.dmax
        covered = cp.zeros(n, bool)
        centers = []
        while len(centers) < nmax:
            deg = (A & ~covered[None]).sum(1)
            deg[covered] = -1
            c = int(deg.argmax())
            dc = int(deg[c])
            if dc < 0:
                break
            if dc == 1:                                    # only isolated configurations left
                rest = cp.asnumpy(cp.nonzero(~covered)[0])[: nmax - len(centers)]
                centers.extend(int(r) for r in rest)
                break
            centers.append(c)
            covered |= A[c]
        return np.array(centers, int)
