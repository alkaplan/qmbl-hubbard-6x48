"""Long fp64 VMC energy of a stripes/ npz on the GPU kernels; error bar from independent walker means.
  python eval_vmc.py npz fortran_samples.txt.gz out.npz [B n_samples thin burn seed]"""
import os, sys, time, numpy as np
_here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(_here, "..", "gpu_kernels"), _here]
from sjb import load_npz, fortran_to_x, check_filling
from hubkern.stripe import StripeKernel
import cupy as cp
P = load_npz(sys.argv[1]); S_PATH, out = sys.argv[2], sys.argv[3]
B, NS, TH, BURN, SEED = [int(a) for a in (sys.argv[4:9] + ["1024", "200", "4", "300", "0"][len(sys.argv[4:9]):])]
prm = {k: np.asarray(P[k], np.float64) for k in ("z", "w", "u", "back", "back_site", "b4", "b4_site") if k in P}
K = StripeKernel(P, dtype="double")
S = np.loadtxt(S_PATH)
X0 = check_filling(P, np.stack([fortran_to_x(c, P["nk"]) for c in S[:, 1:].astype(int)]).astype(np.int8))
rng = np.random.default_rng(SEED)
X = X0[rng.integers(0, len(X0), B)]
t0 = time.time()
X = K.sample(prm, X, BURN, key=int(rng.integers(1 << 62)), p_exchange=0.25)
print("burn", time.time() - t0, flush=True)
E = np.zeros((NS, B))
chunk = 20
for c in range(0, NS, chunk):
    n = min(chunk, NS - c)
    traj = K.sample(prm, X, 1, key=int(rng.integers(1 << 62)), n_samples=n, thin=TH, p_exchange=0.25)
    X = traj[-1]
    for s in range(n):
        E[c + s] = np.asarray(K.eloc(prm, traj[s])) / 288
    cp.get_default_memory_pool().free_all_blocks()
    e = E[:c + n]; wm = e.mean(0)
    print(c + n, f"{time.time()-t0:.0f}s E/site {e.mean():.6f} +- {wm.std(ddof=1)/np.sqrt(B):.6f} (walker means)", flush=True)
    np.savez(out, E=E[:c + n])
