"""minSR for a stripes/ state, all on the GPU kernels: samples, fp64 E_loc and O_k with class-reduced Jastrows.
Parameters: free orbitals z, Jastrows w/u reduced to classes (pairs equivalent under translations by `--period`
along the 48-axis and any translation along the 6-axis), backflow `back`.
  python sr_gpu.py --npz record.npz --samples fortran_samples.txt.gz --out run [--init run/params.npz]
run/params.npz holds the reduced parameters; `to_sjb_npz(npz, run/params.npz, out)` writes a full stripes/ npz (for host.py / the verifier)."""
import os, sys, time, argparse, numpy as np
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(_here, "..", "gpu_kernels"), _here]
from sjb import load_npz, fortran_to_x, check_filling

KEYS = [("back", "back"), ("uc", "u"), ("wc", "w"), ("z", "z")]


def jastrow_classes(P, period=16, ly=48):
    L = P["L"]; lx = L // ly
    X, Y = np.divmod(np.arange(L), ly)
    dX = (X[None, :] - X[:, None]) % lx
    dY = (Y[None, :] - Y[:, None]) % ly
    u, cls = np.unique(((Y[:, None] % period) * lx + dX) * ly + dY, return_inverse=True)
    return cls.reshape(L, L), len(u)


def class_mean(m, cls, n):
    return np.bincount(cls.ravel(), weights=m.ravel(), minlength=n) / np.maximum(np.bincount(cls.ravel(), minlength=n), 1)


def to_sjb(rp, cls):
    out = {"z": rp["z"], "w": rp["wc"][cls], "u": rp["uc"][cls], "back": rp["back"]}
    if "bs" in rp:                                   # site backflow, one set per stripe class y % period
        ycls = np.arange(len(rp["z"]) // 2) % 48 % len(rp["bs"])
        out.update(back_site=rp["bs"][ycls], b4_site=rp["b4s"][ycls])
    return out


def site_backflow_init(back, shell, period):
    bs = np.asarray(back)[np.asarray(shell), :3]     # (4 neighbours, 3)
    return np.repeat(bs[None], period, 0), np.full(period, float(np.asarray(back)[0, 3]))


def to_sjb_npz(npz, reduced, out):
    d = dict(np.load(reduced)); R = dict(np.load(npz))
    cls, _ = jastrow_classes(load_npz(npz), int(d["period"]))
    R.update(to_sjb(d, cls)); np.savez(out, **R)


def main():
    import cupy as cp
    from hubkern.stripe import StripeKernel
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--init", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--walkers", type=int, default=1024); ap.add_argument("--nsamp", type=int, default=4)
    ap.add_argument("--thin", type=int, default=2); ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--tau", type=float, default=0.02); ap.add_argument("--shift", type=float, default=1e-3)
    ap.add_argument("--period", type=int, default=None, help="default: 16, or the --init checkpoint's"); ap.add_argument("--pex", type=float, default=0.25)
    ap.add_argument("--site-backflow", action="store_true", help="free b1..b4 per stripe class and neighbour")
    a = ap.parse_args()
    P = load_npz(a.npz)
    d = np.load(a.init) if a.init else {}
    if a.period is None:
        a.period = int(d["period"]) if "period" in d else 16
    elif "period" in d and int(d["period"]) != a.period:
        raise ValueError(f"--init was optimized with period {int(d['period'])}")
    cls, ncls = jastrow_classes(P, a.period)
    if a.init:
        rp = {k: d[k] for k in d.files if k != "period"}
    else:
        rp = {"z": P["z"], "wc": class_mean(P["w"], cls, ncls), "uc": class_mean(P["u"], cls, ncls), "back": P["back"]}
    keys = list(KEYS)
    if a.site_backflow or "bs" in rp:
        if "bs" not in rp:
            rp["bs"], rp["b4s"] = site_backflow_init(rp["back"], P["shell"], a.period)
        keys += [("b4s", "b4_site"), ("bs", "back_site")]
    C = np.zeros((P["L"], a.period)); C[np.arange(P["L"]), np.arange(P["L"]) % 48 % a.period] = 1
    shapes = [(k, np.shape(rp[k])) for k, _ in keys]
    flat = np.concatenate([np.ravel(rp[k]) for k, _ in keys]).astype(np.float64)
    Cd = None

    def unflat(f):
        out, o = {}, 0
        for k, sh in shapes:
            n = int(np.prod(sh)); out[k] = f[o:o + n].reshape(sh); o += n
        return out

    Ks, Kd = StripeKernel(P, dtype="float"), StripeKernel(P, dtype="double")
    S = np.loadtxt(a.samples)
    X0 = check_filling(P, np.stack([fortran_to_x(c, P["nk"]) for c in S[:, 1:].astype(int)]))
    os.makedirs(a.out, exist_ok=True)
    X = Ks.sample(to_sjb(unflat(flat), cls), np.resize(X0, (a.walkers, X0.shape[1])), 40, key=12345, p_exchange=a.pex)
    log, pool = open(f"{a.out}/log.txt", "a"), cp.get_default_memory_pool()
    for it in range(a.steps):
        t0 = time.time(); prm = to_sjb(unflat(flat), cls)
        T = Ks.sample(prm, X, a.thin, key=1000 + it, n_samples=a.nsamp, thin=a.thin, p_exchange=a.pex)
        X = T[-1]; Xs = T.reshape(-1, T.shape[-1]); Ns = len(Xs)
        es, Os = [], []
        for i in range(0, Ns, a.walkers):
            es.append(Kd.eloc(prm, Xs[i:i + a.walkers]))
            o = Kd.ok(prm, wcls=cls, ucls=cls); B = o["z"].shape[0]
            if "back_site" in o:
                Cd = cp.asarray(C) if Cd is None else Cd
                o["back_site"] = cp.einsum("blnk,lc->bcnk", cp.asarray(o["back_site"]), Cd)
                o["b4_site"] = cp.asarray(o["b4_site"]) @ Cd
            Os.append(cp.concatenate([cp.asarray(o[kk]).reshape(B, -1).astype(cp.float32) for _, kk in keys], axis=1))
        e = np.concatenate(es); O = cp.concatenate(Os); del Os
        O -= O.mean(0, keepdims=True); O *= np.float32(1 / np.sqrt(Ns))
        Tm = (O @ O.T).astype(cp.float64)
        Tm += a.shift * cp.trace(Tm) / Ns * cp.eye(Ns)
        E, V = e.mean(), e.var()
        y = cp.linalg.solve(Tm, cp.asarray((e - E) / np.sqrt(Ns)))
        dth = -a.tau * cp.asnumpy((O.T @ y.astype(cp.float32)).astype(cp.float64))
        del O, Tm; pool.free_all_blocks()
        flat = flat + dth
        msg = (f"{it} E/site {E / 288:.6f} +- {np.sqrt(V / Ns) / 288:.6f} var/site {V / 288:.4f} "
               f"acc {Ks.acceptance:.3f} |dth| {np.abs(dth).max():.2e} t {time.time() - t0:.1f}")
        print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if it % 10 == 9 or it == a.steps - 1:
            np.savez(f"{a.out}/params.npz", period=a.period, **unflat(flat))


if __name__ == "__main__":
    main()
