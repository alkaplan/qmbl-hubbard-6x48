import numpy as np
import cupy as cp
import pytest
from hubkern import Lattice, SlaterJastrowGPU
from hubkern.sj import uhf_orbitals
from hubkern import exact


def make(Lx=4, Ly=4, Nup=3, Ndn=3, U=4.0, tp=0.0, pbc=True, dtype="double", B=2048, seed=0):
    lat = Lattice(Lx, Ly, pbc=pbc, tp=tp)
    m = SlaterJastrowGPU(lat, Nup, Ndn, U, nwalkers=B, dtype=dtype, seed=seed)
    pu, pd, _ = uhf_orbitals(lat, Nup, Ndn, U, init="random", seed=seed)
    rng = np.random.default_rng(seed)
    p = m.get_params()
    p[: lat.L * Nup] = (pu + 0.2 * rng.standard_normal(pu.shape)).ravel()
    p[lat.L * Nup: lat.L * (Nup + Ndn)] = (pd + 0.2 * rng.standard_normal(pd.shape)).ravel()
    p[lat.L * (Nup + Ndn):-1] = 0.3 * rng.standard_normal(m.ncls - 1)
    p[-1] = 0.7
    m.set_params(p)
    m.init_walkers()
    return m


def walker_index(m, cu, cd):
    iu = {c: i for i, c in enumerate(cu)}
    idd = {c: i for i, c in enumerate(cd)}
    pos = cp.asnumpy(m.pos)
    return [(iu[tuple(sorted(pos[w, 0, :m.Nup]))], idd[tuple(sorted(pos[w, 1, :m.Ndn]))]) for w in range(m.B)]


@pytest.mark.parametrize("case", [dict(), dict(tp=-0.3), dict(pbc=False), dict(Lx=3, Ly=4, Nup=4, Ndn=2)])
def test_local_energy_and_logpsi_exact(case):
    m = make(**case, B=256)
    m.sweep(5)
    E, (cu, cd, psi, Hpsi) = exact.exact_energy(m)
    meas = m.measure()
    idx = walker_index(m, cu, cd)
    el_ref = np.array([Hpsi[i, j] / psi[i, j] for i, j in idx])
    lp_ref = np.array([np.log(abs(psi[i, j])) for i, j in idx])
    np.testing.assert_allclose(cp.asnumpy(meas["eloc"]), el_ref, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(cp.asnumpy(meas["logpsi"]), lp_ref, rtol=1e-10, atol=1e-10)
    sg_ref = np.array([np.sign(psi[i, j]) for i, j in idx])
    np.testing.assert_array_equal(cp.asnumpy(meas["sign"]), sg_ref)


def test_log_derivatives_fd():
    m = make(B=64)
    m.sweep(3)
    meas = m.measure()
    O = cp.asnumpy(meas["O"])
    p0 = m.get_params()
    rng = np.random.default_rng(1)
    for k in rng.choice(len(p0), 25, replace=False).tolist() + [len(p0) - 1, len(p0) - 2]:
        h = 1e-6
        lp = []
        for s in (+1, -1):
            p = p0.copy(); p[k] += s * h
            m.set_params(p)
            lp.append(cp.asnumpy(m.measure(gradients=False)["logpsi"]))
        m.set_params(p0)
        fd = (lp[0] - lp[1]) / (2 * h)
        np.testing.assert_allclose(O[:, k], fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", ["double", "float"])
def test_vmc_energy_matches_exact(dtype):
    m = make(B=4096, dtype=dtype)
    E_exact, _ = exact.exact_energy(m)
    m.sweep(50)
    es = []
    for _ in range(100):
        m.sweep(2)
        es.append(cp.asnumpy(m.measure(gradients=False)["eloc"]).astype(np.float64))
    es = np.array(es)  # (T, B)
    per_walker = es.mean(0)
    mean, err = per_walker.mean(), per_walker.std(ddof=1) / np.sqrt(len(per_walker))
    assert abs(mean - E_exact) < 4 * err + 1e-4, (mean, err, E_exact)


def test_sampling_distribution_exact():
    m = make(Lx=2, Ly=3, Nup=2, Ndn=1, B=8192)
    _, (cu, cd, psi, _) = exact.exact_energy(m)
    p = (psi ** 2).ravel() / (psi ** 2).sum()
    m.sweep(50)
    counts = np.zeros(p.size)
    for _ in range(40):
        m.sweep(3)
        for i, j in walker_index(m, cu, cd):
            counts[i * len(cd) + j] += 1
    n = counts.sum()
    mask = p * n > 20
    chi2 = (((counts - n * p) ** 2) / (n * p))[mask].sum()
    # samples are correlated across sweeps; loose check (dof = mask.sum()-1)
    assert chi2 < 5 * mask.sum(), chi2


@pytest.mark.parametrize("dtype", ["double", "float"])
def test_fused_sweep_measure_matches_separate(dtype):
    m = make(B=512, dtype=dtype)
    m.sweep(3)
    fused = m.sweep_measure(4)
    ref = m.measure()
    tol = 1e-9 if dtype == "double" else 2e-3
    for k in ("eloc", "logpsi"):
        np.testing.assert_allclose(cp.asnumpy(fused[k]), cp.asnumpy(ref[k]), rtol=tol, atol=tol)
    np.testing.assert_array_equal(cp.asnumpy(fused["sign"]), cp.asnumpy(ref["sign"]))
    np.testing.assert_allclose(cp.asnumpy(fused["O"]), cp.asnumpy(ref["O"]), rtol=tol * 10, atol=tol * 10)
