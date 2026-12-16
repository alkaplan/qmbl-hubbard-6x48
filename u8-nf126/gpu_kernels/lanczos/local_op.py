"""Learned local-operator step on a 6x48 stripe record: psi_c = (c0 + sum_k c_k O_k) psi, O_k = the sum of the H terms
(hops, U n_up n_dn) in class k (bond direction x position in the stripe unit cell; `hubkern.stripe.local_op_classes`).
psi_c(x)/psi(x) = c.e(x) and E_loc[psi_c](x) = c.g(x)/c.e(x) with e, g from `StripeKernel.eloc_classes` (column 0 is
the identity, so c = (1, alpha, ..., alpha) is the plain Lanczos step psi_LS = (1 + alpha H) psi).

1. Fit: sample |psi|^2, estimate S_ij = <e_i e_j> and H_ij = <e_i g_j> (non-symmetric, zero-variance estimator) and
   solve H c = E S c in the S eigenbasis (eigenvalues below eps * max dropped), with a level shift `--shift` added to
   the non-identity block of H.  Hyperparameters are chosen on a held-out half of the walkers by the reweighted
   energy E(c) = sum (c.e)(c.g) / sum (c.e)^2, then c is refit on all samples.
2. Measure: sample |psi_c|^2 directly (delayed acceptance on |psi|^2 Metropolis proposals, accept with (c.e'/c.e)^2)
   and average E_loc[psi_c] = c.g/c.e.  Error bar: per-walker means, spread over walkers.

  python lanczos/local_op.py --npz ../stripes/record_6x48_U8_N132.npz --samples ../stripes/fortran_samples_400.txt.gz \
      --U 8 --period 8 --walkers 256 --pilot 16 --nmeas 32
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from hubkern.stripe import StripeKernel, local_op_classes
from score_ls import load_npz, init_walkers


def reweighted(c, E, G):
    w = E @ c
    return float((w * (G @ c)).sum() / (w * w).sum())


def solve(E, G, eps=1e-8, shift=0.0):
    """Lowest right eigenvector of H c = lam S c (sampled S, H) in the well-conditioned S subspace, c0 = 1."""
    N = len(E)
    S = E.T @ E / N
    H = E.T @ G / N
    d = np.sqrt(np.diag(S))
    d = np.where(d > 0, d, 1.0)                     # all-zero columns (e.g. U = 0) are dropped by the eps cut
    Sn, Hn = S / np.outer(d, d), H / np.outer(d, d)
    Hn = Hn + shift * np.diag(np.r_[0.0, np.ones(len(d) - 1)])
    lam, V = np.linalg.eigh(Sn)
    keep = lam > eps * lam.max()
    T = V[:, keep] / np.sqrt(lam[keep])
    ev, U = np.linalg.eig(T.T @ Hn @ T)
    best = None
    for i in np.argsort(ev.real):
        if abs(ev[i].imag) > 1e-10 * abs(ev[i].real):
            continue
        c = (T @ U[:, i].real) / d
        if abs(c[0]) < 1e-12:
            continue
        c = c / c[0]
        # skip eigenvectors with negligible overlap with psi (spurious low roots from noise)
        if (E @ c).mean() ** 2 / ((E @ c) ** 2).mean() < 0.5:
            continue
        best = c
        break
    return best


def fit(E, G, B, eps_grid, shift_grid, log):
    """Pick (eps, shift) on held-out walkers.  E, G: (n_meas, B, n)."""
    nm, _, n = E.shape
    half = np.arange(B) < B // 2
    Ea, Ga = E[:, half].reshape(-1, n), G[:, half].reshape(-1, n)
    Eb, Gb = E[:, ~half].reshape(-1, n), G[:, ~half].reshape(-1, n)
    res = []
    for eps in eps_grid:
        for sh in shift_grid:
            ca, cb = solve(Ea, Ga, eps, sh), solve(Eb, Gb, eps, sh)
            if ca is None or cb is None:
                continue
            cv = 0.5 * (reweighted(ca, Eb, Gb) + reweighted(cb, Ea, Ga))
            res.append((cv, eps, sh))
            log(f"  eps {eps:.0e} shift {sh:.0e}: held-out E/site {cv:.6f}")
    if not res:
        raise RuntimeError("no stable eigenvector on either half: more pilot samples needed")
    cv, eps, sh = min(res)
    Eall, Gall = E.reshape(-1, n), G.reshape(-1, n)
    return solve(Eall, Gall, eps, sh), dict(eps=eps, shift=sh, heldout=cv, grid=res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--U", type=float, default=8.0)
    ap.add_argument("--lx", type=int, default=6)
    ap.add_argument("--ly", type=int, default=48)
    ap.add_argument("--period", type=int, default=8, help="stripe unit cell along y (ly = all positions)")
    ap.add_argument("--spin", action="store_true", help="separate hop classes per spin species")
    ap.add_argument("--xpar", action="store_true", help="separate hop classes by the bond's x parity")
    ap.add_argument("--samples", default=None)
    ap.add_argument("--walkers", type=int, default=256)
    ap.add_argument("--burn", type=int, default=300)
    ap.add_argument("--pilot", type=int, default=16, help="|psi|^2 measurements per walker for the fit")
    ap.add_argument("--pilot-every", type=int, default=4, help="sweeps between pilot measurements")
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-10, 1e-8, 1e-6, 1e-4])
    ap.add_argument("--shift", type=float, nargs="+", default=[0.0, 1e-3, 1e-2, 1e-1, 1.0])
    ap.add_argument("--coef", default=None, help="npz with c (skip the fit)")
    ap.add_argument("--ls-burn", type=int, default=20)
    ap.add_argument("--nmeas", type=int, default=32)
    ap.add_argument("--meas-every", type=int, default=2)
    ap.add_argument("--prop-sweeps", type=int, default=1)
    ap.add_argument("--p-exchange", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="local_op")
    a = ap.parse_args(argv)

    P = load_npz(a.npz)
    L = P["L"]
    params = {k: np.asarray(P[k]) for k in ("z", "w", "u", "back", "back_site", "b4", "b4_site") if k in P}
    if "back_site" in params:
        params.pop("back", None)
    hc, uc, KC, names = local_op_classes(P["nb"], a.lx, a.ly, a.period, a.spin, a.xpar)
    cls = (hc, uc, KC)
    K = StripeKernel(P, U=a.U)
    rng = np.random.default_rng(a.seed)
    key = iter(range(10**6 * (a.seed + 1), 10**9))
    t0 = time.time()
    log = lambda *s: print(f"[{time.time() - t0:7.0f}s]", *s, flush=True)
    log(f"{KC} classes + identity")

    X = init_walkers(P, a.walkers, a.samples, a.seed)
    X = K.sample(params, X, a.burn, key=next(key), p_exchange=a.p_exchange)
    log(f"burn-in {a.burn} sweeps, E/site {K.eloc(params, X).mean() / L:.6f}, acc {K.acceptance:.3f}")

    summary = dict(npz=os.path.basename(a.npz), U=a.U, period=a.period, spin=a.spin, xpar=a.xpar, n_classes=KC,
                   walkers=a.walkers)
    if a.coef:
        d = np.load(a.coef)
        c, hc, uc = d["c"], d["hcls"], d["ucls"]
        KC = len(c) - 1
        cls = (hc, uc, KC)
        summary["n_classes"] = KC
        log(f"--coef: {KC} classes + identity from {a.coef}")
    else:
        E, G = [], []
        for i in range(a.pilot):
            X = K.sample(params, X, a.pilot_every, key=next(key), p_exchange=a.p_exchange)
            e, g = K.eloc_classes(params, X, cls)
            E.append(e); G.append(g)
            if i == 0:
                log(f"first pilot batch done")
        E, G = np.array(E), np.array(G)
        log(f"pilot {E.shape[0] * E.shape[1]} samples: E0/site {G[..., 0].mean() / L:.6f}")
        Ef, Gf = E.reshape(-1, KC + 1), G.reshape(-1, KC + 1)
        grid = np.linspace(-0.02, 0.02, 4001)
        cl = lambda al: np.r_[1.0, np.full(KC, al)]
        ew = [reweighted(cl(x), Ef, Gf) for x in grid]
        alpha = float(grid[int(np.argmin(ew))])
        log(f"plain Lanczos on the pilot: alpha {alpha:.4g}, reweighted E/site {min(ew) / L:.6f}")
        c, info = fit(E, G, a.walkers, a.eps, a.shift, lambda s: log(s.replace("E/site", "E")))
        log(f"fit: eps {info['eps']:.0e} shift {info['shift']:.0e}, held-out E/site {info['heldout'] / L:.6f}, "
            f"in-sample reweighted E/site {reweighted(c, Ef, Gf) / L:.6f}")
        summary.update(pilot_samples=int(Ef.shape[0]), E0_pilot_site=float(Gf[:, 0].mean() / L),
                       alpha_lanczos=alpha, E_lanczos_reweighted_site=float(min(ew) / L),
                       fit_eps=info["eps"], fit_shift=info["shift"], E_heldout_site=info["heldout"] / L,
                       E_fit_reweighted_site=reweighted(c, Ef, Gf) / L)
        np.savez(a.out + "_pilot.npz", E=E, G=G)
    # self-contained: also a host_state.py --params file (lattice, base wavefunction, U, c, class map)
    np.savez(a.out + "_coef.npz", c=c, hcls=hc, ucls=uc, names=np.array([str(n) for n in names]), U=a.U,
             **{k: P[k] for k in ("L", "nup", "nho", "nb", "shell")}, **params)
    log("c = " + " ".join(f"{v:.4g}" for v in c))

    def wfun(Xc, full):
        r = K.eloc_classes(params, Xc, cls, children=full)
        return (r[0] @ c, r[1] @ c) if full else (r @ c, None)

    w, _ = wfun(X, False)
    nacc = ntry = 0
    rec = {"els": [], "e0": [], "w": []}

    def step():
        nonlocal X, w, nacc, ntry
        Xp = K.sample(params, X, a.prop_sweeps, key=next(key), p_exchange=a.p_exchange)
        wp, _ = wfun(Xp, False)
        acc = rng.random(len(wp)) < (wp / w) ** 2
        X = np.where(acc[:, None], Xp, X); w = np.where(acc, wp, w)
        nacc += int(acc.sum()); ntry += len(acc)

    for _ in range(a.ls_burn):
        step()
    log(f"psi_c burn-in {a.ls_burn} steps, DA acceptance {nacc / max(ntry, 1):.3f}")
    nacc = ntry = 0
    for i in range(a.nmeas):
        for _ in range(a.meas_every):
            step()
        e, g = K.eloc_classes(params, X, cls)
        we, wg = e @ c, g @ c
        rec["els"].append(wg / we); rec["e0"].append(g[:, 0]); rec["w"].append(we)
        A = np.array(rec["els"]) / L
        cm = A.mean(0)
        err = cm.std(ddof=1) / np.sqrt(len(cm)) if len(cm) > 1 else float("nan")
        summary.update(nmeas=i + 1, samples=int(A.size), E_site=float(A.mean()), err_site=float(err),
                       E0_on_psic_site=float(np.array(rec["e0"]).mean() / L), da_acceptance=nacc / max(ntry, 1),
                       seconds=time.time() - t0)
        np.savez(a.out + ".npz", c=c, hcls=cls[0], ucls=cls[1], **{k: np.array(v) for k, v in rec.items()})
        with open(a.out + ".json", "w") as f:
            json.dump(summary, f, indent=1)
        log(f"meas {i + 1}/{a.nmeas}: E/site {A.mean():.6f} +- {err:.2e}  DA acc {summary['da_acceptance']:.3f}")
    return summary


if __name__ == "__main__":
    print(json.dumps(main()))
