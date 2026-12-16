"""QMBL verifier host state for the generalised 6x48 stripe SJB state (per-site backflow back_site/b4_site or the
record's shell-uniform back): log psi by hubkern CachedLogpsi, fp64 rank-k updates of cached configurations.

    python op_verify.py score --state python:stripes/host_gen.py:build --params state.npz ...

state.npz from export_state.py.  hubkern from $QMBL_HUBKERN, else ../gpu_kernels.  Run the verifier with
XLA_PYTHON_CLIENT_PREALLOCATE=false so CuPy gets GPU memory."""
import os
import sys
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
PKEYS = ("L", "nup", "nho", "nb", "shell")
WKEYS = ("z", "w", "u", "back", "back_site", "b4_site")


def load_state(path):
    d = np.load(path)
    P = {k: d[k] for k in PKEYS}
    for k in ("L", "nup", "nho"):
        P[k] = int(P[k])
    params = {k: np.asarray(d[k], np.float64) for k in WKEYS if k in d.files}
    return P, params, float(d["U"]) if "U" in d.files else 8.0


def kernel_path():
    """Put hubkern first on sys.path: $QMBL_HUBKERN if set, else the bundled gpu_kernels/."""
    p = os.environ.get("QMBL_HUBKERN") or os.path.join(_here, "..", "gpu_kernels")
    p = os.path.abspath(p)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


def build(params_path):
    kernel_path()
    from hubkern.stripe import StripeKernel
    from hubkern.vcache import CachedLogpsi
    P, params, U = load_state(params_path)
    f = CachedLogpsi(StripeKernel(P, U=U, dtype="double"), params)
    print(f"host_gen: L={P['L']} nup={P['nup']} nho={P['nho']} U={U} keys={sorted(params)}", file=sys.stderr)

    def logpsi(x):
        return np.asarray(f(np.asarray(x, np.int8)), np.complex128)
    return logpsi
