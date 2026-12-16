"""QMBL verifier host state (python:host_state.py:build) for the 6x48 stripe Slater-Jastrow-backflow family,
optionally with one Lanczos step: psi_LS = psi (1 + alpha E_loc).

--params: an npz with sjb.load_npz keys (L, nup, nho, nb, shell, z, w, u, back | back_site + b4 | b4_site), U, and
optionally alpha (no alpha or alpha = 0: the plain state through CachedLogpsi), or the learned local-operator step
psi_c = psi (c0 + sum_k c_k e_k) with c (KC + 1,), hcls (2 L NH,), ucls (L,) from lanczos/local_op.py's *_coef.npz.
"""
import os, sys
import numpy as np

HUBKERN = os.environ.get("QMBL_HUBKERN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_kernels"))


def build(params_path):
    sys.path.insert(0, HUBKERN)
    from hubkern.stripe import StripeKernel
    from hubkern.vcache import CachedLogpsi
    from hubkern.lslogpsi import LSLogpsi, LocalOpLogpsi
    d = np.load(params_path)
    P = {k: d[k] for k in ("L", "nup", "nho", "nb", "shell")}
    for k in ("L", "nup", "nho"):
        P[k] = int(P[k])
    params = {k: np.asarray(d[k], np.float64)
              for k in ("z", "w", "u", "back", "back_site", "b4", "b4_site") if k in d.files}
    if "back_site" in params:
        params.pop("back", None)
    U = float(d["U"]) if "U" in d.files else 8.0
    alpha = float(d["alpha"]) if "alpha" in d.files else 0.0
    K = StripeKernel(P, U=U, dtype="double")
    if "c" in d.files:
        c = np.asarray(d["c"], np.float64)
        f = LocalOpLogpsi(K, params, c, (d["hcls"], d["ucls"], len(c) - 1))
    else:
        f = LSLogpsi(K, params, alpha) if alpha else CachedLogpsi(K, params)
    print(f"host_state: U={U} alpha={alpha} L={P['L']} nup={P['nup']}", file=sys.stderr)

    if not os.environ.get("QMBL_HOST_TIMING"):
        def logpsi(x):
            return np.asarray(f(np.asarray(x, np.int8)), np.complex128)
        return logpsi
    import collections, time
    st = dict(t0=time.perf_counter(), last=None, idle=0.0, hist=collections.Counter(), busy=collections.Counter())

    def logpsi(x):
        t = time.perf_counter()
        if st["last"] is not None:
            st["idle"] += t - st["last"]
        r = np.asarray(f(np.asarray(x, np.int8)), np.complex128)
        st["last"] = t2 = time.perf_counter()
        b = 1 << max(0, len(x) - 1).bit_length()
        st["hist"][b] += 1; st["busy"][b] += t2 - t
        if t2 - st["t0"] > 60:
            print(f"host_timing: 60s window idle {st['idle']:.1f}s busy "
                  + " ".join(f"n<={k}:{st['hist'][k]}calls/{st['busy'][k]:.1f}s" for k in sorted(st["hist"]))
                  + f" stats {getattr(f, 'stats', {})}", file=sys.stderr, flush=True)
            st.update(t0=t2, idle=0.0, hist=collections.Counter(), busy=collections.Counter())
        return r

    return logpsi
