"""Burn-in transient from random starts vs short-range Jastrow strength. usage: transient_probe.py params.npz scale [scale ...]
Scales the density (w) and spin (u) Jastrow entries between sites at lattice distance <= 1 (incl. on-site)."""
import sys, os, numpy as np
sys.path.insert(0, os.environ.get("QMBL_HUBKERN", os.path.expanduser("~/bundle_u12/gpu_kernels")))
from hubkern.stripe import StripeKernel
d = np.load(sys.argv[1]); P = {k: d[k] for k in ("nb", "shell")}; P.update(L=int(d["L"]), nup=int(d["nup"]), nho=int(d["nho"]))
base = {k: np.asarray(d[k], np.float64) for k in ("z", "w", "u", "back", "back_site", "b4") if k in d.files}
K = StripeKernel(P, U=float(d["U"]), dtype="double"); L, LX, LY = P["L"], 6, 48
x, y = np.arange(L) // LY, np.arange(L) % LY
dx = np.abs(x[:, None] - x[None]); dx = np.minimum(dx, LX - dx); dy = np.abs(y[:, None] - y[None]); dy = np.minimum(dy, LY - dy)
near = (dx + dy) <= 1
B, THIN, N, PEX = 128, 4, 60, float(os.environ.get("PEX", 0.5))
for s in map(float, sys.argv[2:]):
    p = dict(base); p["w"] = np.where(near, s * base["w"], base["w"]); p["u"] = np.where(near, s * base["u"], base["u"])
    rng = np.random.default_rng(3); X = np.zeros((B, 2 * L), np.int8)
    for b in range(B):
        X[b, rng.choice(L, P["nup"], replace=False)] = 1; X[b, L + rng.choice(L, L - P["nho"], replace=False)] = 1
    T = K.sample(p, X, 1, 9, n_samples=N, thin=THIN, p_exchange=PEX)
    E = np.array([K.eloc(p, T[i]).mean() for i in range(N)]); lp = np.array([np.real(K.logpsi(p, T[i])).mean() for i in range(N)])
    plat_E, plat_l = E[-15:].mean(), lp[-15:].mean()
    tE = next((1 + (i + 1) * THIN for i in range(N) if all(abs(E[j] - plat_E) < 0.3 for j in range(i, N))), None)
    tl = next((1 + (i + 1) * THIN for i in range(N) if all(abs(lp[j] - plat_l) < 1.0 for j in range(i, N))), None)
    print(f"scale {s}: plateau E {plat_E:.3f} log|psi| {plat_l:.1f}; settles (|dE|<0.3, |dlog|<1) after {tE} / {tl} kernel sweeps; "
          f"E at sweeps 1,9,33,65: {E[0]:.1f} {E[2]:.1f} {E[8]:.2f} {E[16]:.2f}", flush=True)
