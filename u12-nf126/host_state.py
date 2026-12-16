"""QMBL verifier host state (python:host_state.py:build) for the 6x48 stripe Slater-Jastrow-backflow family.

--params: an npz with sjb.load_npz keys (L, nup, nho, nb, shell, z, w, u, back | back_site + b4) and U.
logpsi(x) is evaluated with qmbl-hubbard's CachedLogpsi on a fp64 StripeKernel (same values as sjb.make_logpsi).
"""
import os, sys
import numpy as np

HUBKERN = os.environ.get("QMBL_HUBKERN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_kernels"))


def build(params_path):
    sys.path.insert(0, HUBKERN)
    from hubkern.stripe import StripeKernel
    from hubkern.vcache import CachedLogpsi
    d = np.load(params_path)
    P = {k: d[k] for k in ("L", "nup", "nho", "nb", "shell")}
    for k in ("L", "nup", "nho"):
        P[k] = int(P[k])
    params = {k: np.asarray(d[k], np.float64) for k in ("z", "w", "u", "back", "back_site", "b4") if k in d.files}
    if "back_site" in params:
        params.pop("back", None)
    U = float(d["U"]) if "U" in d.files else 12.0
    f = CachedLogpsi(StripeKernel(P, U=U, dtype="double"), params)

    def logpsi(x):
        x = np.asarray(x, np.int8)
        return np.asarray(f(x), np.complex128)

    return logpsi
