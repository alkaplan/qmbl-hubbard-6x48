"""What separates high- and low-log|psi| chains? StripeKernel chains from random starts; per chain: median log|psi|,
hole-stripe phase and amplitude along y (period 6), staggered-moment sign pattern. usage: modes_probe.py params.npz [p_exchange]"""
import sys, os, numpy as np
sys.path.insert(0, os.environ.get("QMBL_HUBKERN", os.path.expanduser("~/bundle_u12/gpu_kernels")))
from hubkern.stripe import StripeKernel
d = np.load(sys.argv[1]); pex = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
P = {k: d[k] for k in ("nb", "shell")}; P.update(L=int(d["L"]), nup=int(d["nup"]), nho=int(d["nho"]))
params = {k: np.asarray(d[k], np.float64) for k in ("z", "w", "u", "back", "back_site", "b4") if k in d.files}
if "back_site" in params: params.pop("back", None)
K = StripeKernel(P, U=float(d["U"]), dtype="double"); L = P["L"]; LX, LY = 6, 48
B, BURN, N = int(os.environ.get("B", 128)), int(os.environ.get("BURN", 128)), int(os.environ.get("N", 64))
rng = np.random.default_rng(5); X = np.zeros((B, 2 * L), np.int8)
for b in range(B):
    X[b, rng.choice(L, P["nup"], replace=False)] = 1; X[b, L + rng.choice(L, L - P["nho"], replace=False)] = 1
T = K.sample(params, X, BURN, 11, n_samples=N, thin=2, p_exchange=pex)          # (N, B, 2L)
lp = np.stack([np.real(K.logpsi(params, T[i])) for i in range(N)])            # (N, B)
med = np.median(lp, 0); c = np.median(med); hi = med >= c + 1.0
up, dn = T[..., :L].astype(float), T[..., L:].astype(float)
# site index convention: check both (x fastest / y fastest) by which gives a period-6 hole profile
for order in ("y-major", "x-major"):
    hole = 1 - up - dn; sz = up - dn
    h = hole.reshape(N, B, LY, LX) if order == "y-major" else hole.reshape(N, B, LX, LY).transpose(0, 1, 3, 2)
    s = sz.reshape(N, B, LY, LX) if order == "y-major" else sz.reshape(N, B, LX, LY).transpose(0, 1, 3, 2)
    prof = h.mean((0, 3))                                                       # (B, LY)
    f = (prof * np.exp(-2j * np.pi * np.arange(LY) / 6)).sum(1) / LY            # period-6 hole stripe
    stag = (s * ((-1.0) ** (np.arange(LY)[:, None] + np.arange(LX)[None, :]))).mean((0, 3))  # (B, LY)
    print(f"[{order}] stripe amp hi {np.abs(f[hi]).mean():.4f} lo {np.abs(f[~hi]).mean():.4f}; phase(deg) hi",
          np.round(np.degrees(np.angle(f[hi]))[:10]).astype(int), "lo", np.round(np.degrees(np.angle(f[~hi]))[:10]).astype(int))
    ph = np.degrees(np.angle(f)); bins = np.round(ph / 60).astype(int) % 6      # 6 translations of a period-6 stripe
    for k in range(6):
        sel = bins == k
        if sel.any(): print(f"   phase bin {k*60:3d}deg: {sel.sum():3d} chains, log|psi| median {np.median(med[sel]) - c:+.2f}, high {hi[sel].sum()}")
    sp = (np.abs(f) < 0.5 * np.median(np.abs(f))).sum(); print(f"   weak-stripe chains (domain walls?) {sp}")
    print(f"   staggered |m| hi {np.abs(stag[hi]).mean():.4f} lo {np.abs(stag[~hi]).mean():.4f}; mean profile hi", np.round(prof[hi].mean(0)[:12], 3))
print(f"chains {B}, high {hi.sum()}, log|psi| chain-median spread {np.ptp(med):.2f}, acc {K.acceptance:.3f}")
np.savez("modes_probe.npz", lp=lp, med=med, T=T[-1])
