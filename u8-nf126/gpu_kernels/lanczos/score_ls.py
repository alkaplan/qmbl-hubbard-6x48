"""Score a one-Lanczos-step state psi_LS = psi (1 + alpha E_loc) on a 6x48 stripe record (fp64).

Samples |psi_LS|^2 directly: each step proposes x' = `--prop-sweeps` Metropolis sweeps of |psi|^2 (hops + site
exchanges) and accepts with min(1, (1 + alpha E_loc(x'))^2 / (1 + alpha E_loc(x))^2) (delayed acceptance; the
psi kernel is reversible, so the chain targets |psi|^2 (1 + alpha E_loc)^2).  Every `--meas-every` steps it records
E_LS(x) from `StripeKernel.eloc_lanczos`.  Error bar: per-chain time averages, spread over chains.
`--alpha auto` picks alpha from a |psi|^2 pilot by exact reweighting, E(a) = sum (1+a e)(e+a g) / sum (1+a e)^2,
within `--alpha-range`.

  python lanczos/score_ls.py --npz ../stripes/record_6x48_U8_N132.npz --U 8 --alpha auto --walkers 64 --nmeas 4
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from hubkern.stripe import StripeKernel


def load_npz(path):
    d = np.load(path)
    P = {k: d[k] for k in d.files}
    for k in ("L", "nup", "nho"):
        P[k] = int(P[k])
    return P


def fortran_to_x(iconf, nk):
    L = len(iconf); x = np.zeros(2 * L, np.int8)
    x[nk] = (iconf == 1) | (iconf == 0); x[L + nk] = (iconf == 1) | (iconf == 2)
    return x


def init_walkers(P, B, samples, seed):
    L = P["L"]
    if samples:
        S = np.loadtxt(samples)
        C = S[:, 1:].astype(int) if S.shape[1] == L + 1 else S.astype(int)
        return np.stack([fortran_to_x(C[b % len(C)], P["nk"]) for b in range(B)])
    rng = np.random.default_rng(seed)
    X = np.zeros((B, 2 * L), np.int8)
    for b in range(B):
        X[b, rng.choice(L, L - P["nho"], replace=False)] = 1
        X[b, L + rng.choice(L, P["nup"], replace=False)] = 1
    return X


def reweight(e, g, a):
    w = 1 + a * e
    return (w * (e + a * g)).sum() / (w * w).sum()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--U", type=float, default=8.0)
    ap.add_argument("--alpha", default="auto")
    ap.add_argument("--alpha-range", type=float, nargs=2, default=(-0.1, 0.05))
    ap.add_argument("--samples", default=None, help="Fortran samples (E, codes) to start from; else random + burn-in")
    ap.add_argument("--walkers", type=int, default=256)
    ap.add_argument("--burn", type=int, default=300, help="|psi|^2 burn-in sweeps")
    ap.add_argument("--pilot", type=int, default=8, help="|psi|^2 pilot measurements for --alpha auto")
    ap.add_argument("--ls-burn", type=int, default=20, help="psi_LS burn-in steps")
    ap.add_argument("--nmeas", type=int, default=50, help="E_LS measurements per walker")
    ap.add_argument("--meas-every", type=int, default=2)
    ap.add_argument("--prop-sweeps", type=int, default=1)
    ap.add_argument("--p-exchange", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="score_ls")
    a = ap.parse_args(argv)

    P = load_npz(a.npz)
    L = P["L"]
    params = {k: np.asarray(P[k]) for k in ("z", "w", "u", "back", "back_site", "b4", "b4_site") if k in P}
    if "back_site" in params:
        params.pop("back", None)
    for k in ("back_site", "b4_site"):
        if k in P:
            params[k] = np.asarray(P[k])
    K = StripeKernel(P, U=a.U)
    rng = np.random.default_rng(a.seed)
    key = iter(range(10**6 * (a.seed + 1), 10**9))
    t0 = time.time()
    log = lambda *s: print(f"[{time.time() - t0:7.0f}s]", *s, flush=True)

    X = init_walkers(P, a.walkers, a.samples, a.seed)
    X = K.sample(params, X, a.burn, key=next(key), p_exchange=a.p_exchange)
    log(f"burn-in {a.burn} sweeps, E/site {K.eloc(params, X).mean() / L:.6f}, acc {K.acceptance:.3f}")

    if a.alpha == "auto":
        E0, G = [], []
        for i in range(a.pilot):
            X = K.sample(params, X, 4, key=next(key), p_exchange=a.p_exchange)
            _, e0, g = K.eloc_lanczos(params, X, 0.0)
            E0.append(e0); G.append(g)
        E0, G = np.concatenate(E0), np.concatenate(G)
        grid = np.linspace(*a.alpha_range, 2001)
        ew = np.array([reweight(E0, G, x) for x in grid])
        alpha = float(grid[ew.argmin()])
        log(f"pilot {E0.size} samples: E0/site {E0.mean() / L:.6f}, alpha {alpha:.4g}, "
            f"reweighted E_LS/site {ew.min() / L:.6f}")
    else:
        alpha = float(a.alpha)

    e = K.eloc(params, X)
    nacc = ntry = 0
    rec = {"els": [], "e0": [], "g": []}

    def step():
        nonlocal X, e, nacc, ntry
        Xp = K.sample(params, X, a.prop_sweeps, key=next(key), p_exchange=a.p_exchange)
        ep = K.eloc(params, Xp)
        r = ((1 + alpha * ep) / (1 + alpha * e)) ** 2
        acc = rng.random(len(r)) < r
        X = np.where(acc[:, None], Xp, X); e = np.where(acc, ep, e)
        nacc += int(acc.sum()); ntry += len(acc)

    for _ in range(a.ls_burn):
        step()
    log(f"psi_LS burn-in {a.ls_burn} steps, DA acceptance {nacc / max(ntry, 1):.3f}")
    nacc = ntry = 0
    summary = {}
    for i in range(a.nmeas):
        for _ in range(a.meas_every):
            step()
        els, e0, g = K.eloc_lanczos(params, X, alpha)
        rec["els"].append(els); rec["e0"].append(e0); rec["g"].append(g)
        A = np.array(rec["els"]) / L
        cm = A.mean(0)
        err = cm.std(ddof=1) / np.sqrt(len(cm)) if len(cm) > 1 else float("nan")
        E0s = np.array(rec["e0"]) / L
        summary = dict(npz=os.path.basename(a.npz), U=a.U, alpha=alpha, walkers=a.walkers, nmeas=i + 1,
                       samples=int(A.size), E_LS_site=float(A.mean()), err_site=float(err),
                       E0_on_LS_site=float(E0s.mean()), da_acceptance=nacc / max(ntry, 1),
                       seconds=time.time() - t0)
        np.savez(a.out + ".npz", alpha=alpha, **{k: np.array(v) for k, v in rec.items()})
        with open(a.out + ".json", "w") as f:
            json.dump(summary, f, indent=1)
        log(f"meas {i + 1}/{a.nmeas}: E_LS/site {A.mean():.6f} +- {err:.2e}  DA acc {summary['da_acceptance']:.3f}")
    return summary


if __name__ == "__main__":
    print(json.dumps(main()))
