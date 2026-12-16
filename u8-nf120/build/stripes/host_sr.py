"""QMBL verifier host state for the 6x48 stripe Slater-Jastrow-backflow family (log psi by hubkern CachedLogpsi:
fp64 rank-k updates of cached configurations on the GPU).

    python op_verify.py score --state python:stripes/host_sr.py:build --params state.npz ...

state.npz from export_sr_state.py (sjb keys + U).  hubkern is found at $QMBL_HUBKERN, else ../gpu_kernels
(alkaplan/qmbl-hubbard main).  Run the verifier with XLA_PYTHON_CLIENT_PREALLOCATE=false so CuPy gets GPU memory."""
import os
import sys
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))


def build(params_path):
    for p in (os.path.join(_here, "..", "gpu_kernels"), os.environ.get("QMBL_HUBKERN", "")):  # last wins
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    from hubkern.stripe import StripeKernel
    from hubkern.vcache import CachedLogpsi
    d = np.load(params_path)
    P = {k: d[k] for k in ("L", "nup", "nho", "nb", "shell")}
    for k in ("L", "nup", "nho"):
        P[k] = int(P[k])
    params = {k: np.asarray(d[k], np.float64) for k in ("z", "w", "u", "back")}
    U = float(d["U"]) if "U" in d.files else 8.0
    f = CachedLogpsi(StripeKernel(P, U=U, dtype="double"), params)
    print(f"host_sr: L={P['L']} nup={P['nup']} nho={P['nho']} U={U}", file=sys.stderr)

    def logpsi(x):
        return np.asarray(f(np.asarray(x, np.int8)), np.complex128)
    return logpsi
