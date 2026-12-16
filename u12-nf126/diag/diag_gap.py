"""Seed-gap diagnostics for a 6x48 stripe npz: StripeKernel chains at several exchange-move fractions.
usage: diag_gap.py params.npz out_prefix [p_exchange ...]"""
import sys, time, os
import numpy as np
sys.path.insert(0, os.environ.get("QMBL_HUBKERN", os.path.expanduser("~/bundle_u12/gpu_kernels")))
from hubkern.stripe import StripeKernel

npz, pre = sys.argv[1], sys.argv[2]
pex = [float(v) for v in sys.argv[3:]] or [0.0, 0.25, 0.5]
B, BURN, N = int(os.environ.get("B", 256)), int(os.environ.get("BURN", 300)), int(os.environ.get("N", 600))
d = np.load(npz)
P = {k: d[k] for k in ("L", "nup", "nho", "nb", "shell")}
for k in ("L", "nup", "nho"): P[k] = int(P[k])
params = {k: np.asarray(d[k], np.float64) for k in ("z", "w", "u", "back", "back_site", "b4") if k in d.files}
if "back_site" in params: params.pop("back", None)
K = StripeKernel(P, U=float(d["U"]), dtype="double")
L, nup, nho = P["L"], P["nup"], P["nho"]


def rand_x(B, rng):
    x = np.zeros((B, 2 * L), np.int8)
    for b in range(B):
        x[b, rng.choice(L, nup, replace=False)] = 1; x[b, L + rng.choice(L, L - nho, replace=False)] = 1
    return x


def tau_int(x):
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)
    ac /= ac[0]; t = 0.5
    for k in range(1, n):
        t += ac[k]
        if k >= 6 * t: break
    return t


for p in pex:
    t0 = time.time(); rng = np.random.default_rng(int(1000 * p) + 7)
    X = rand_x(B, rng)
    traj = K.sample(params, X, BURN, rng.integers(2**31), n_samples=N, thin=1, p_exchange=p)
    acc = K.acceptance
    E = np.stack([K.eloc(params, traj[i]) for i in range(N)])        # (N, B)
    np.save(f"{pre}_pex{p}.npy", E)
    m = E.mean(); cm = E.mean(0)                                      # chain means
    n2 = N // 2; sp = np.concatenate([E[:n2], E[n2:2 * n2]], 1)       # split R-hat
    W = sp.var(0, ddof=1).mean(); Bv = n2 * sp.mean(0).var(ddof=1); rhat = np.sqrt(((n2 - 1) / n2 * W + Bv / n2) / W)
    tau_g = tau_int(E.mean(1)); tau_c = np.median([tau_int(E[:, b]) for b in range(0, B, 8)])
    naive = E.std() / np.sqrt(E.size)
    errs = {bs: E[: N // bs * bs].mean(1).reshape(-1, bs).mean(1).std(ddof=1) / np.sqrt(N // bs) for bs in (1, 5, 20, 50, 100, 200)}
    th = N // 3; e1, e3 = E[:th].mean(), E[-th:].mean()
    s1 = E[:th].mean(1).std() * np.sqrt(2 * tau_g / th); s3 = E[-th:].mean(1).std() * np.sqrt(2 * tau_g / th)
    print(f"pex {p}: B {B} burn {BURN} N {N} acc {acc:.3f} E {m:.4f} var {E.var():.2f} {time.time()-t0:.0f}s")
    print(f"  chain means: sd {cm.std():.3f} (iid-expected {E.std()/np.sqrt(N)*np.sqrt(2*tau_c):.3f}), min {cm.min():.2f} max {cm.max():.2f}; split R-hat {rhat:.4f}")
    print(f"  tau_int: chain-avg {tau_g:.1f}, per-chain median {tau_c:.1f} sweeps; naive err {naive:.4f}")
    print("  err vs block (sweeps): " + " ".join(f"{k}:{v:.4f}" for k, v in errs.items()))
    print(f"  first third {e1:.4f}({s1:.4f}) last third {e3:.4f}({s3:.4f}) diff {e3-e1:+.4f}", flush=True)
