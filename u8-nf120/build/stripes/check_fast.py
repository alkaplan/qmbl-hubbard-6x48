"""Check fastel against sjb + the verifier's Hamiltonian (generic local energy) on Fortran samples:
PYTHONPATH=<qrec verifier> python check_fast.py record_6x48_U8_N120.npz samples.txt[.gz] NF"""
import sys, numpy as np, jax, jax.numpy as jnp
from sjb import load_npz, init_params, make_logpsi, fortran_to_x
from fastel import make_fast
from qrec_verify.hamiltonians import hubbard, square_bonds
P = load_npz(sys.argv[1]); S = np.loadtxt(sys.argv[2]); nf = int(sys.argv[3])
ener, confs = S[:, 0], S[:, 1:].astype(int)
X = np.stack([fortran_to_x(c, P["nk"]) for c in confs])[::40]
hi, H, _ = hubbard(6, 48, nf, nf, 8.0)
params = init_params(P)
lp = jax.jit(jax.vmap(make_logpsi(P), in_axes=(None, 0)))
_, eloc, lz = make_fast(P, square_bonds(6, 48, ("P", "P"))[0], 8.0)
ef = np.asarray(jax.jit(eloc)(params, X))
worst = 0.0
for k in range(len(X)):
    xp, mels = H.get_conn_padded(X[k])
    l0 = lp(params, jnp.asarray(X[k][None]))[0]
    l1 = lp(params, jnp.asarray(np.asarray(xp)))
    eg = np.sum(np.asarray(mels) * np.exp(np.asarray(l1) - l0))
    worst = max(worst, abs(eg - ef[k]))
    print(k, ener[::40][k], eg.real / 288, ef[k] / 288)
print("max |E_fast - E_generic| (total) =", worst)
pa = dict(params, alpha=jnp.asarray(-0.01))
l1 = np.asarray(jax.jit(lz)(pa, X[:4]))
l0 = np.asarray(lp(params, jnp.asarray(X[:4])))
print("lanczos check:", np.abs(np.exp(l1 - l0) - (1 - 0.01 * ef[:4])).max())
