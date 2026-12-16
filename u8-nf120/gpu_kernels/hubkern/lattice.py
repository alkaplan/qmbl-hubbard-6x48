import numpy as np


class Lattice:
    """Lx x Ly square lattice, periodic (pbc=True) or open, nn hopping t and nnn t'."""

    def __init__(self, Lx, Ly, pbc=True, t=1.0, tp=0.0):
        self.Lx, self.Ly, self.pbc, self.t, self.tp = Lx, Ly, pbc, t, tp
        self.L = Lx * Ly
        self.coords = np.array([(i % Lx, i // Lx) for i in range(self.L)])
        self.nn = self._shell([(1, 0), (-1, 0), (0, 1), (0, -1)])
        self.nnn = self._shell([(1, 1), (-1, -1), (1, -1), (-1, 1)])

    def site(self, x, y):
        if self.pbc:
            return (x % self.Lx) + self.Lx * (y % self.Ly)
        if 0 <= x < self.Lx and 0 <= y < self.Ly:
            return x + self.Lx * y
        return -1

    def _shell(self, dirs):
        out = np.full((self.L, len(dirs)), -1, dtype=np.int32)
        for i, (x, y) in enumerate(self.coords):
            for d, (dx, dy) in enumerate(dirs):
                j = self.site(x + dx, y + dy)
                out[i, d] = j if j != i else -1
        # duplicate bonds (e.g. Lx=2 with pbc) are kept: each counts as a separate hop
        return out

    def hopping(self):
        """(hnbr, hamp): H_kin = sum_{a,d} hamp[a,d] c^dag_{hnbr[a,d]} c_a."""
        if self.tp == 0.0:
            return self.nn.copy(), np.where(self.nn >= 0, -self.t, 0.0)
        hn = np.concatenate([self.nn, self.nnn], axis=1)
        ha = np.concatenate([np.where(self.nn >= 0, -self.t, 0.0),
                             np.where(self.nnn >= 0, -self.tp, 0.0)], axis=1)
        return hn, ha

    def hopping_matrix(self):
        hn, ha = self.hopping()
        K = np.zeros((self.L, self.L))
        for a in range(self.L):
            for d in range(hn.shape[1]):
                if hn[a, d] >= 0:
                    K[hn[a, d], a] += ha[a, d]
        return K

    def jastrow_classes(self):
        """(cls, ncls): cls[i, j] = symmetry-distinct displacement class, 0 = on-site."""
        keys = {}
        cls = np.zeros((self.L, self.L), dtype=np.int64)
        for i in range(self.L):
            for j in range(self.L):
                dx = self.coords[j, 0] - self.coords[i, 0]
                dy = self.coords[j, 1] - self.coords[i, 1]
                if self.pbc:
                    dx, dy = dx % self.Lx, dy % self.Ly
                    dx, dy = min(dx, self.Lx - dx), min(dy, self.Ly - dy)
                else:
                    dx, dy = abs(dx), abs(dy)
                if self.Lx == self.Ly:
                    dx, dy = max(dx, dy), min(dx, dy)
                key = (dx, dy)
                if key not in keys:
                    keys[key] = len(keys) if key != (0, 0) else -1
                cls[i, j] = keys[key]
        # renumber so that on-site is 0
        uniq = sorted(set(cls.ravel().tolist()))
        remap = {c: n for n, c in enumerate(uniq)}
        cls = np.vectorize(remap.get)(cls)
        return cls, len(uniq)
