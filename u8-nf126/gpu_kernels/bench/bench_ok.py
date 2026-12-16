"""O_k throughput on the 6x48 record state.  Usage: python bench/bench_ok.py <stripes dir>"""
import os, sys, time
import numpy as np, cupy as cp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
D = sys.argv[1]; sys.path.insert(0, D)
import sjb
from hubkern.stripe import StripeKernel
P = sjb.load_npz(os.path.join(D, "record_6x48_U8_N132.npz"))
S = np.loadtxt(os.path.join(D, "fortran_samples_400.txt.gz"))
X = np.stack([sjb.fortran_to_x(c.astype(int), P["nk"]) for c in S[:, 1:]])
params = {k: np.asarray(v) for k, v in sjb.init_params(P).items()}
d = np.abs(np.arange(288)[:, None] - np.arange(288)[None])
cls = np.minimum(d, 287 - d + 1) % 50
for B in (64, 256, 512):
    K = StripeKernel(P)
    Xb = np.resize(X, (B, X.shape[1]))
    for dt in (("float", "double") if B <= 256 else ("float",)):
        for c in (None, cls):
            K.ok(params, Xb, ok_dtype=dt, wcls=c, ucls=c); cp.cuda.Device().synchronize()
            t = time.time()
            for _ in range(5):
                O = K.ok(params, ok_dtype=dt, wcls=c, ucls=c)
            cp.cuda.Device().synchronize()
            del O
            print(f"B={B} {dt} {'classes' if c is not None else 'dense w/u'}: {5 * B / (time.time() - t):.0f} O_k samples/s")
