"""Check: local energies of sjb.logpsi under the verifier's Hubbard Hamiltonian vs the Fortran ones on Fortran samples."""
import sys, numpy as np, jax, jax.numpy as jnp
from sjb import *
from qrec_verify.hamiltonians import hubbard   # PYTHONPATH must include the qrec verifier repo
P = load_npz(sys.argv[1]); S = np.loadtxt(sys.argv[2])
ener, confs = S[:, 0], S[:, 1:].astype(int)
X = np.stack([fortran_to_x(c, P["nk"]) for c in confs])
hi, H, _ = hubbard(6, 48, 132, 132, 8.0)
params = init_params(P); lp = jax.jit(jax.vmap(make_logpsi(P), in_axes=(None, 0)))
err = []
for k in range(len(X)):
    xp, mels = H.get_conn_padded(X[k])
    l0 = lp(params, jnp.asarray(X[k][None]))[0]; l1 = lp(params, jnp.asarray(np.asarray(xp)))
    e = float(np.real(np.sum(np.asarray(mels) * np.exp(np.asarray(l1) - l0)))) / 288
    err.append(abs(e - ener[k]))
err = np.array(err); k = int(err.argmax())
print(f"{len(err)} samples: max |dE/site| = {err.max():.2e} (sample {k}), median {np.median(err):.2e}, "
      f"max over samples 1.. = {err[1:].max():.2e}")
