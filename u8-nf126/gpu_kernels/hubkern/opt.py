"""Stochastic reconfiguration (natural gradient) for SlaterJastrowGPU."""
import numpy as np
import cupy as cp


def sr_step(model, nsweeps_between=2, nmeas=4, lr=0.05, diag_shift=1e-3, max_norm=None):
    """One SR iteration. Samples nmeas * B configurations; returns (E/site, err/site, var)."""
    Es, Os = [], []
    for _ in range(nmeas):
        m = model.sweep_measure(nsweeps_between, gradients=True)
        Es.append(m["eloc"].astype(cp.float64))
        Os.append(m["O"])
    E = cp.concatenate(Es)
    O = cp.concatenate(Os)
    Ns = E.size
    Em = E.mean()
    Oc = O - O.mean(0)
    Ec = E - Em
    F = Oc.T @ Ec / Ns
    S = Oc.T @ Oc / Ns
    S += diag_shift * cp.diag(cp.diag(S)) + 1e-6 * cp.eye(S.shape[0])
    d = cp.linalg.solve(S, F)
    if max_norm is not None:
        nrm = float(cp.sqrt(d @ S @ d))
        if nrm * lr > max_norm:
            d *= max_norm / (nrm * lr)
    p = model.get_params() - lr * cp.asnumpy(d)
    model.set_params(p)
    # per-walker means for an error estimate that is robust to intra-walker autocorrelation
    per_walker = cp.stack(Es).mean(0)
    err = float(per_walker.std() / np.sqrt(per_walker.size))
    L = model.L
    return float(Em) / L, err / L, float(Ec.var())


def evaluate(model, nblocks=50, nsweeps_between=2, nmeas_per_block=4):
    """Fixed-parameter energy with blocking over time; returns (E/site, err/site)."""
    blocks = []
    for _ in range(nblocks):
        acc = 0.0
        for _ in range(nmeas_per_block):
            acc += model.sweep_measure(nsweeps_between, gradients=False)["eloc"].astype(cp.float64)
        blocks.append(acc / nmeas_per_block)
    blk = cp.stack(blocks)          # (nblocks, B)
    per_walker = blk.mean(0)
    L = model.L
    return float(per_walker.mean()) / L, float(per_walker.std() / np.sqrt(per_walker.size)) / L
