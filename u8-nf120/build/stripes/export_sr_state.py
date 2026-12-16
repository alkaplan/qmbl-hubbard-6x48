"""Write one verifier state file from a record npz and SR parameters (sr.py {z, Jw, Ju, back}):
python export_sr_state.py record_6x48_U8_N120.npz sr_step30_params.npz state.npz [U]
The output holds the sjb keys (L, nup, nho, nb, shell, z, w, u, back) plus U, read by host_sr.py."""
import sys
import numpy as np


def to_sjb_np(P, e, period=12, lx=6, ly=48):
    """numpy copy of sr.make_ext(P)[1]: stripe-periodic Jastrow tables (period, L) -> full symmetric (L, L)."""
    L = int(P["L"])
    X, Y = np.arange(L) // ly, np.arange(L) % ly
    D = ((X[None, :] - X[:, None]) % lx) * ly + (Y[None, :] - Y[:, None]) % ly
    cls = Y % period

    def full(T):
        a = np.asarray(T, np.float64)[cls[:, None], D]
        return 0.5 * (a + a.T)
    return {"z": np.asarray(e["z"], np.float64), "w": full(e["Jw"]), "u": full(e["Ju"]),
            "back": np.asarray(e["back"], np.float64)}


def main():
    rec, srp, out = sys.argv[1:4]
    U = float(sys.argv[4]) if len(sys.argv) > 4 else 8.0
    d = np.load(rec)
    P = {k: d[k] for k in ("L", "nup", "nho", "nb", "shell")}
    Q = np.load(srp)
    p = to_sjb_np(P, {k: Q[k] for k in ("z", "Jw", "Ju", "back")})
    try:                                   # cross-check against sr.py's JAX conversion when JAX is around
        import jax.numpy as jnp
        from sr import make_ext
        Pf = {k: (int(v) if v.ndim == 0 else v) for k, v in P.items()}
        ref = make_ext(Pf)[1]({k: jnp.asarray(Q[k]) for k in ("z", "Jw", "Ju", "back")})
        dev = max(float(np.max(np.abs(np.asarray(ref[k]) - p[k]))) for k in p)
        print(f"max |numpy - sr.make_ext| = {dev:.1e}", file=sys.stderr)
        assert dev == 0.0
    except ImportError:
        pass
    np.savez(out, **P, **p, U=U)


if __name__ == "__main__":
    main()
