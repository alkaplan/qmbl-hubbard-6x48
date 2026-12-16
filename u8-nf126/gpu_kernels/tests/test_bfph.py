"""6x48-stripe backflow kernels (bfph.cu / stripe.py) vs an independent numpy reference.

Reference: the sjb.py state (stripes/) evaluated densely, and E_loc = sum_x' H_xx' psi(x')/psi(x) with the
second-quantised Hubbard H in NetKet orbital order (all down orbitals, then all up orbitals)."""
import os
import numpy as np
import cupy as cp
import pytest
from hubkern.stripe import StripeKernel, x_to_codes, codes_to_x, local_op_classes


def lattice(lx, ly):
    L = lx * ly
    site = lambda X, Y: (X % lx) * ly + (Y % ly)
    nb = np.array([[site(X, Y + 1), site(X, Y - 1), site(X + 1, Y), site(X - 1, Y)]
                   for X in range(lx) for Y in range(ly)])
    return L, nb, np.array([0, 0, 1, 1])


def ref_logpsi(P, prm, x):
    L, nb, sh = P["L"], P["nb"], P["shell"]
    z, w, u = prm["z"], prm["w"], prm["u"]
    if "back_site" in prm:
        bs, b4 = prm["back_site"], prm["b4"]
    else:
        bs = np.broadcast_to(prm["back"][sh, :3][None], (L, 4, 3)); b4 = np.full(L, prm["back"][0, 3])
    ndn, up = x[:L].astype(float), x[L:].astype(float); hole = 1 - ndn
    dbl, emp, sd = up * ndn, hole * (1 - up), (1 - up) * ndn
    q, s = up - hole, up + hole - 1
    lj = 0.5 * q @ w @ q + 0.5 * s @ u @ s
    rows = []
    for zz, occ, is_a, a1, a3, bb2, bb3, sg in ((z[:L], up, dbl, emp, sd, sd, emp, 1.0),
                                                 (z[L:], hole, emp, dbl, sd, sd, dbl, -1.0)):
        for i in np.nonzero(occ)[0]:
            n = nb[i]
            if is_a[i]:
                coef = sg * (bs[i, :, 0] * a1[n] + bs[i, :, 2] * a3[n])
                self_ = b4[i] if np.any(a1[n] > 0) else 1.0
            else:
                coef = sg * (bs[i, :, 1] * bb2[n] + bs[i, :, 2] * bb3[n])
                self_ = 1.0
            rows.append(self_ * zz[i] + coef @ zz[n])
    sgn, ld = np.linalg.slogdet(np.array(rows))
    par = int(np.sum(hole * np.arange(L))) % 2
    return lj + ld + 1j * np.pi * (((sgn < 0) + par) % 2)


def ref_eloc(P, prm, x, t=1.0, U=8.0):
    L, nb = P["L"], P["nb"]
    l0 = ref_logpsi(P, prm, x)
    e = U * np.sum(x[:L] * x[L:])
    bonds = {(i, j) for i in range(L) for j in nb[i, [0, 2]]}
    for i, j in bonds:
        for off in (0, L):
            a, b = off + i, off + j
            if x[a] == x[b]:
                continue
            src, dst = (a, b) if x[a] else (b, a)
            lo, hi = min(src, dst), max(src, dst)
            sgn = (-1) ** int(x[lo + 1:hi].sum())
            x2 = x.copy(); x2[src], x2[dst] = 0, 1
            e += -t * sgn * np.exp(ref_logpsi(P, prm, x2) - l0)
    return e.real


def random_state(lx=4, ly=6, nup=10, nho=14, seed=0, per_site=False):
    rng = np.random.default_rng(seed)
    L, nb, sh = lattice(lx, ly)
    P = dict(L=L, nup=nup, nho=nho, nb=nb, shell=sh)
    d = np.minimum(np.abs(np.arange(L)[:, None] - np.arange(L)[None]), 3)
    prm = dict(z=rng.normal(size=(2 * L, L)), w=-0.3 * np.exp(-d) + 0.02 * rng.normal(size=(L, L)),
               u=0.2 * np.exp(-d) + 0.02 * rng.normal(size=(L, L)), back=rng.normal(scale=0.4, size=(2, 4)))
    prm["w"] = 0.5 * (prm["w"] + prm["w"].T); prm["u"] = 0.5 * (prm["u"] + prm["u"].T)
    if per_site:
        prm["back_site"] = rng.normal(scale=0.4, size=(L, 4, 3)); prm["b4"] = 1 + rng.normal(scale=0.3, size=L)
    X = []
    for _ in range(12):
        x = np.zeros(2 * L, np.int8)
        x[rng.choice(L, L - nho, replace=False)] = 1
        x[L + rng.choice(L, nup, replace=False)] = 1
        X.append(x)
    return P, prm, np.array(X)


def test_codes_roundtrip():
    _, _, X = random_state()
    np.testing.assert_array_equal(codes_to_x(x_to_codes(X, 24)), X)


@pytest.mark.parametrize("per_site", [False, True])
def test_eloc_logpsi_vs_reference(per_site):
    P, prm, X = random_state(per_site=per_site, seed=1 + per_site)
    K = StripeKernel(P)
    e = K.eloc(prm, X)
    er = np.array([ref_eloc(P, prm, x) for x in X])
    np.testing.assert_allclose(e, er, rtol=0, atol=1e-8 * np.abs(er).max())
    lp = K.logpsi(prm, X)
    lr = np.array([ref_logpsi(P, prm, x) for x in X])
    np.testing.assert_allclose(lp.real, lr.real, atol=1e-10)
    np.testing.assert_allclose(np.exp(1j * (lp.imag - lr.imag)), 1, atol=1e-12)


def test_sampler_consistency_and_update_drift():
    P, prm, X = random_state(seed=3, per_site=True)
    K = StripeKernel(P)
    Xs = K.sample(prm, X, 20, key=5)
    assert 0.01 < K.acceptance < 0.9
    assert np.all(Xs[:, :24].sum(1) == 24 - 14) and np.all(Xs[:, 24:].sum(1) == 10)
    assert not np.array_equal(Xs, X)
    # Woodbury-tracked state (no refresh) vs recomputation from scratch
    m = K.m
    m.sweep(1000)
    m.sweep(1000, p_exchange=0.5)
    W, ld, sg = m.W.copy(), m.logdet.copy(), m.occ_sign()
    Xc = codes_to_x(cp.asnumpy(m.codes))
    lr = np.array([ref_logpsi(P, prm, x) for x in Xc])
    lj = 0.5 * np.einsum("bi,ij,bj->b", Xc[:, 24:] - (1 - Xc[:, :24]), prm["w"], Xc[:, 24:] - (1 - Xc[:, :24]))
    s = Xc[:, 24:] + (1 - Xc[:, :24]) - 1
    lj = lj + 0.5 * np.einsum("bi,ij,bj->b", s, prm["u"], s)
    np.testing.assert_allclose(cp.asnumpy(ld) + lj, lr.real, atol=1e-8)
    m.refresh()
    assert float(cp.abs(W - m.W).max() / cp.abs(m.W).max()) < 1e-8


@pytest.mark.parametrize("nup,pex", [(1, 0.0), (1, 0.5), (2, 0.25)])
def test_sampler_distribution_two_sites(nup, pex):
    """2x4 lattice with nup ups / nup downs (hops, or hops + site exchanges): visit frequencies match |psi|^2 (chi^2)."""
    import itertools
    lx, ly = 2, 4
    P, prm, _ = random_state(lx, ly, nup=nup, nho=8 - nup, seed=7)
    L = P["L"]
    confs = []
    for dn, up in itertools.product(itertools.combinations(range(L), nup), repeat=2):
        x = np.zeros(2 * L, np.int8); x[list(dn)] = 1; x[L + np.array(up)] = 1
        confs.append(x)
    confs = np.array(confs)
    p = np.exp(2 * np.array([ref_logpsi(P, prm, x).real for x in confs])); p /= p.sum()
    K = StripeKernel(P)
    X = np.repeat(confs[:1], 512, 0)
    counts = np.zeros(len(confs))
    idx = {c.tobytes(): k for k, c in enumerate(confs)}
    X = K.sample(prm, X, 300, key=1, p_exchange=pex)
    for it in range(30):
        X = K.sample(prm, X, 30, key=100 + it, p_exchange=pex)
        for x in X:
            counts[idx[x.tobytes()]] += 1
    exp = p * counts.sum()
    keep = exp > 5
    chi2 = np.sum((counts[keep] - exp[keep]) ** 2 / exp[keep])
    assert chi2 < keep.sum() + 6 * np.sqrt(2 * keep.sum())


STRIPES = os.path.join(os.path.dirname(__file__), "..", "..", "stripes")


@pytest.mark.skipif(not os.path.exists(os.path.join(STRIPES, "record_6x48_U8_N132.npz")),
                    reason="stripes/ record files not present")
@pytest.mark.parametrize("nf,samples", [(132, "fortran_samples_400.txt.gz")])
def test_record_vs_fortran(nf, samples):
    import sys
    sys.path.insert(0, STRIPES)
    import sjb
    P = sjb.load_npz(os.path.join(STRIPES, f"record_6x48_U8_N{nf}.npz"))
    S = np.loadtxt(os.path.join(STRIPES, samples))
    X = np.stack([sjb.fortran_to_x(c.astype(int), P["nk"]) for c in S[:, 1:]])
    e = StripeKernel(P).eloc(sjb.init_params(P), X) / P["L"]
    assert np.abs(e - S[:, 0]).max() < 1e-7


def test_sample_trajectory_and_aliases():
    P, prm, X = random_state(seed=4, per_site=True)
    prm2 = dict(prm); prm2["b4_site"] = prm2.pop("b4")
    K = StripeKernel(P)
    T = K.sample(prm2, X, 5, key=2, n_samples=6, thin=2)
    assert T.shape == (6, 12, 48)
    Xe = K.sample(prm, X, 5 + 5 * 2, key=2)
    np.testing.assert_array_equal(T[-1], Xe)      # same RNG stream -> same chain
    np.testing.assert_allclose(K.eloc(prm2, T[-1]), np.array([ref_eloc(P, prm, x) for x in T[-1]]), rtol=1e-8)


def test_cached_logpsi_verifier_chain():
    """NetKet-style Metropolis (hops and exchanges, one batched call per step) through CachedLogpsi:
    every value must match the dense reference, including repeat queries and far-away batches."""
    from hubkern.vcache import CachedLogpsi
    P, prm, X = random_state(seed=11, per_site=True)
    L, nb = P["L"], P["nb"]
    f = CachedLogpsi(StripeKernel(P), prm, capacity=64)
    rng = np.random.default_rng(0)

    def propose(x):
        x = x.copy()
        while True:
            i = rng.integers(L); j = nb[i, rng.integers(4)]
            if rng.random() < 0.5:
                o = rng.integers(2) * L
                if x[o + i] != x[o + j]:
                    x[o + i], x[o + j] = x[o + j], x[o + i]; return x
            elif x[i] != x[j] and x[L + i] != x[L + j] and x[i] != x[L + i]:
                x[i], x[j] = x[j], x[i]; x[L + i], x[L + j] = x[L + j], x[L + i]; return x

    def check(xs, lp):
        ref = np.array([ref_logpsi(P, prm, x) for x in xs])
        assert np.abs(lp.real - ref.real).max() < 1e-9
        assert np.abs(np.exp(1j * (lp.imag - ref.imag)) - 1).max() < 1e-12

    sig = X.copy(); lsig = f(sig)
    for step in range(200):
        xp = np.stack([propose(x) for x in sig])
        lp = f(xp)
        if step % 40 == 0:
            check(xp, lp)
        acc = rng.random(len(sig)) < np.exp(2 * (lp.real - lsig.real))
        sig[acc] = xp[acc]; lsig[acc] = lp[acc]
    check(sig, lsig)
    assert f.stats["child"] > 10 * f.stats["scratch"]
    conn = np.array([propose(x) for x in sig[:4] for _ in range(30)])
    check(conn, f(conn))
    check(X, f(X))                                         # repeat check on the very first queries
    far = np.array([propose(propose(propose(x))) for x in random_state(seed=12, per_site=True)[2]])
    check(far, f(far))


def test_cached_logpsi_small_capacity_and_shared_kernel():
    """Batches needing more parents/rebuilds than slots are split into rounds; re-parameterising the shared
    StripeKernel does not leak into an existing CachedLogpsi."""
    from hubkern.vcache import CachedLogpsi
    P, prm, X = random_state(seed=21, per_site=True)
    L, nb = P["L"], P["nb"]
    K = StripeKernel(P)
    f = CachedLogpsi(K, prm, capacity=16)
    rng = np.random.default_rng(1)

    def hop(x):
        x = x.copy()
        while True:
            o = rng.integers(2) * L; i = rng.integers(L); j = nb[i, rng.integers(4)]
            if x[o + i] != x[o + j]:
                x[o + i], x[o + j] = x[o + j], x[o + i]; return x

    def check(xs, lp):
        ref = np.array([ref_logpsi(P, prm, x) for x in xs])
        assert np.abs(lp.real - ref.real).max() < 1e-9
        assert np.abs(np.exp(1j * (lp.imag - ref.imag)) - 1).max() < 1e-12

    check(X, f(X))
    conn = np.array([hop(x) for x in X for _ in range(8)])           # 12 parents > 16 // 4
    check(conn, f(conn))
    far = np.array([hop(hop(hop(hop(x)))) for x in X for _ in range(6)])  # many rank-limit rebuilds
    check(far, f(far))
    prm2 = dict(prm, w=prm["w"] + 0.3 * np.eye(L))
    K.set_params(prm2)
    new = np.array([hop(hop(x)) for x in random_state(seed=22, per_site=True)[2]])
    check(new, f(new))
    mix = np.concatenate([np.array([hop(c) for c in conn[:20]]), new])
    check(mix, f(mix))




@pytest.mark.parametrize("per_site", [False, True])
def test_ok_vs_finite_differences(per_site):
    P, prm, X = random_state(seed=5, per_site=per_site)
    K = StripeKernel(P)
    rng = np.random.default_rng(1)
    for dt, tol in (("double", 2e-8), ("float", 1e-6)):
        O = {k: cp.asnumpy(v) for k, v in K.ok(prm, X, ok_dtype=dt).items()}
        assert set(O) == set(prm)
        for key in O:
            for _ in range(3):
                idx = tuple(rng.integers(n) for n in np.shape(prm[key]))
                h = 1e-6
                pp = {k: np.array(v, copy=True) for k, v in prm.items()}; pp[key][idx] += h
                pm = {k: np.array(v, copy=True) for k, v in prm.items()}; pm[key][idx] -= h
                fd = np.array([(ref_logpsi(P, pp, x).real - ref_logpsi(P, pm, x).real) / (2 * h) for x in X[:3]])
                np.testing.assert_allclose(O[key][(slice(0, 3),) + idx], fd, atol=tol * max(1, np.abs(fd).max()))
    cls = np.minimum(np.abs(np.arange(P["L"])[:, None] - np.arange(P["L"])[None]), 5)
    Oc = K.ok(prm, ok_dtype="double", wcls=cls, ucls=cls)
    Od = K.ok(prm, ok_dtype="double")
    for k in ("w", "u"):
        ref = np.stack([np.bincount(cls.ravel(), weights=o.ravel()) for o in cp.asnumpy(Od[k])])
        np.testing.assert_allclose(cp.asnumpy(Oc[k]), ref, atol=1e-12)


def test_sample_on_sample_ok():
    P, prm, X = random_state(seed=6, per_site=True)
    K = StripeKernel(P)
    got = []
    T = K.sample(prm, X, 3, key=1, n_samples=3, thin=1, on_sample=lambda i, O: got.append(cp.asnumpy(O["b4"])),
                 ok_kw=dict(ok_dtype="double"))
    ref = cp.asnumpy(StripeKernel(P).ok(prm, T[-1], ok_dtype="double")["b4"])
    assert len(got) == 3
    np.testing.assert_allclose(got[-1], ref, atol=1e-9)


def test_ok_many_classes_and_param_update():
    P, prm, X = random_state(seed=7, per_site=True)
    L = P["L"]
    K = StripeKernel(P)
    cls = (np.arange(L * L) * 20).reshape(L, L)                  # > 8192 classes: global-atomic path
    Od = K.ok(prm, X, ok_dtype="double")
    Oc = K.ok(prm, ok_dtype="double", wcls=cls, ucls=cls)
    for k in ("w", "u"):
        ref = np.stack([np.bincount(cls.ravel(), weights=o.ravel(), minlength=cls.max() + 1)
                        for o in cp.asnumpy(Od[k])])
        np.testing.assert_allclose(cp.asnumpy(Oc[k]), ref, atol=1e-12)
    T = K.sample(prm, X, 2, key=3)
    prm2 = dict(prm, z=prm["z"] + 0.1)
    got = K.ok(prm2, ok_dtype="double")                             # walkers kept, W rebuilt for prm2
    ref = StripeKernel(P).ok(prm2, T, ok_dtype="double")
    for k in got:
        np.testing.assert_allclose(cp.asnumpy(got[k]), cp.asnumpy(ref[k]), atol=1e-9)


def ref_eloc_lanczos(P, prm, x, alpha, t=1.0, U=8.0):
    L, nb = P["L"], P["nb"]
    def lls(y):
        return ref_logpsi(P, prm, y) + np.log(1 + alpha * ref_eloc(P, prm, y, t, U) + 0j)
    l0 = lls(x)
    e = U * np.sum(x[:L] * x[L:])
    for i, j in {(i, j) for i in range(L) for j in nb[i, [0, 2]]}:
        for off in (0, L):
            a, b = off + i, off + j
            if x[a] == x[b]:
                continue
            src, dst = (a, b) if x[a] else (b, a)
            lo, hi = min(src, dst), max(src, dst)
            sgn = (-1) ** int(x[lo + 1:hi].sum())
            x2 = x.copy(); x2[src], x2[dst] = 0, 1
            e += -t * sgn * np.exp(lls(x2) - l0)
    return e.real


@pytest.mark.parametrize("per_site", [False, True])
def test_eloc_lanczos(per_site):
    P, prm, X = random_state(seed=31, per_site=per_site)
    K = StripeKernel(P)
    alphas = np.array([0.0, -0.05, 0.1])
    els, e0, _ = K.eloc_lanczos(prm, X[:4], alphas)
    np.testing.assert_allclose(els[0], e0, atol=1e-9)
    np.testing.assert_allclose(e0, [ref_eloc(P, prm, x) for x in X[:4]], atol=1e-8)
    for ia in (1, 2):
        ref = [ref_eloc_lanczos(P, prm, x, alphas[ia]) for x in X[:4]]
        np.testing.assert_allclose(els[ia], ref, rtol=1e-8, atol=1e-8)


def ref_eclass(P, prm, x, hcls, ucls, KC, t=1.0, U=8.0):
    """(O_k psi)(x)/psi(x) for every class k (bond class from hcls of the up species, U by ucls)."""
    L, nb = P["L"], P["nb"]
    NH = nb.shape[1]
    l0 = ref_logpsi(P, prm, x)
    e = np.zeros(KC, complex)
    np.add.at(e, ucls, U * x[:L] * x[L:])
    for i in range(L):
        for d in range(NH):
            j = nb[i, d]
            for off in (0, L):
                a, b = off + i, off + j
                if not (x[a] == 1 and x[b] == 0):
                    continue
                lo, hi = min(a, b), max(a, b)
                sgn = (-1) ** int(x[lo + 1:hi].sum())
                x2 = x.copy(); x2[a], x2[b] = 0, 1
                e[hcls[i * NH + d]] += -t * sgn * np.exp(ref_logpsi(P, prm, x2) - l0)
    return e.real


@pytest.mark.parametrize("per_site", [False, True])
def test_eloc_classes(per_site):
    P, prm, X = random_state(seed=37, per_site=per_site)
    K = StripeKernel(P)
    hc, uc, KC, names = local_op_classes(P["nb"], 4, 6, period=3)
    assert KC == 9
    e, g = K.eloc_classes(prm, X[:3], (hc, uc, KC))
    _, e0, g0 = K.eloc_lanczos(prm, X[:3], 0.0)
    np.testing.assert_allclose(e[:, 0], 1.0)
    np.testing.assert_allclose(g[:, 0], e0, atol=1e-9)
    np.testing.assert_allclose(e[:, 1:].sum(1), e0, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(g[:, 1:].sum(1), g0, rtol=1e-8, atol=1e-8)
    for b in range(3):
        np.testing.assert_allclose(e[b, 1:], ref_eclass(P, prm, X[b], hc, uc, KC), rtol=1e-8, atol=1e-8)
    # g_k(x) = sum_x' H_xx' psi(x')/psi(x) e_k(x') (+ H_xx e_k(x)), brute force with the reference e_k
    L, nb = P["L"], P["nb"]
    x = X[0]
    l0 = ref_logpsi(P, prm, x)
    ref = 8.0 * np.sum(x[:L] * x[L:]) * ref_eclass(P, prm, x, hc, uc, KC)
    for i, j in {(i, j) for i in range(L) for j in nb[i, [0, 2]]}:
        for off in (0, L):
            a, b = off + i, off + j
            if x[a] == x[b]:
                continue
            src, dst = (a, b) if x[a] else (b, a)
            lo, hi = min(src, dst), max(src, dst)
            x2 = x.copy(); x2[src], x2[dst] = 0, 1
            ref = ref - (-1) ** int(x[lo + 1:hi].sum()) * np.exp(ref_logpsi(P, prm, x2) - l0).real * \
                ref_eclass(P, prm, x2, hc, uc, KC)
    np.testing.assert_allclose(g[0, 1:], ref, rtol=1e-8, atol=1e-8)


def test_local_op_logpsi(per_site=True):
    """LocalOpLogpsi (verifier log psi_c) == log psi + log(c.e) with e from eloc_classes, including far queries."""
    from hubkern.lslogpsi import LocalOpLogpsi
    P, prm, X = random_state(seed=41, per_site=per_site)
    K = StripeKernel(P)
    hc, uc, KC, _ = local_op_classes(P["nb"], 4, 6, period=3)
    c = np.r_[1.0, np.random.default_rng(0).normal(scale=0.05, size=KC)]
    f = LocalOpLogpsi(StripeKernel(P), prm, c, (hc, uc, KC), capacity=16)
    lp = f(X)
    e = K.eloc_classes(prm, X, (hc, uc, KC), children=False)
    w = e @ c
    ref = K.logpsi(prm, X) + np.log(np.abs(w)) + 1j * np.pi * (w < 0)
    assert np.abs(lp.real - ref.real).max() < 1e-9
    assert np.abs(np.exp(1j * (lp.imag - ref.imag)) - 1).max() < 1e-12
    Y = X.copy()                                           # one-hop neighbours, served from the cached slots
    L, nb = P["L"], P["nb"]
    for b in range(len(Y)):
        for i in range(L):
            j = nb[i, 0]
            if Y[b, L + i] != Y[b, L + j]:
                Y[b, L + i], Y[b, L + j] = Y[b, L + j], Y[b, L + i]
                break
    e = K.eloc_classes(prm, Y, (hc, uc, KC), children=False)
    w = e @ c
    ref = K.logpsi(prm, Y) + np.log(np.abs(w)) + 1j * np.pi * (w < 0)
    lp = f(Y)
    assert np.abs(lp.real - ref.real).max() < 1e-9
    assert np.abs(np.exp(1j * (lp.imag - ref.imag)) - 1).max() < 1e-12


@pytest.mark.parametrize("per_site", [False, True])
def test_child_eloc_mat(per_site):
    from hubkern.bfph import one_hop_children, child_eloc, child_eloc_mat
    P, prm, X = random_state(seed=41, per_site=per_site)
    K = StripeKernel(P)
    K.sample(prm, X[:3], 2, key=0)
    pidx, cc, _, _ = one_hop_children(K.m)
    pidx, cc = pidx[:40], cc[:40]
    e1, r1, he1, st1 = (cp.asnumpy(v) for v in child_eloc(K.m, pidx, cc))
    e2, r2, he2, st2 = (cp.asnumpy(v) for v in child_eloc_mat(K.m, pidx, cc, chunk=16))
    assert (st1 >= 0).all() and (st2 >= 0).all()
    np.testing.assert_allclose(r2, r1, rtol=1e-10)
    np.testing.assert_allclose(he2, he1, rtol=1e-8, atol=1e-8)
    ref = [ref_eloc(P, prm, x) for x in codes_to_x(cp.asnumpy(cc)[:8])]
    np.testing.assert_allclose(e2[:8], ref, rtol=1e-8, atol=1e-8)
