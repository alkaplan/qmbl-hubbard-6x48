"""QMBL host state: 6x48 stripe Slater-Jastrow-backflow, log psi by CachedLogpsi (rank-k updates on the GPU).
--state python:host.py:build --params state.npz   (any stripes/ record npz)"""
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
for p in (os.environ.get("QMBL_HUBBARD", ""), os.path.join(_here, "..", "gpu_kernels"), _here):
    if p and p not in sys.path:
        sys.path.insert(0, p)
import numpy as np


def build(params_path):
    from sjb import load_npz
    from hubkern.stripe import StripeKernel
    from hubkern.vcache import CachedLogpsi
    P = load_npz(params_path)
    params = {k: np.asarray(P[k], np.float64) for k in ("z", "w", "u", "back", "back_site", "b4", "b4_site") if k in P}
    f = CachedLogpsi(StripeKernel(P, dtype="double"), params)

    def logpsi(x):
        return np.asarray(f(np.asarray(x, np.int8)), np.complex128)
    return logpsi
