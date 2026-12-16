import os as _os; _H = _os.path.dirname(_os.path.abspath(__file__))
import sys, pickle; sys.path.insert(0, _os.path.join(_H, '..', 'src'))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
import sr
from stripe_state import neighbours
from kernel_vmc import kernel_params
src, dst = sys.argv[1], sys.argv[2]
nb, shell = neighbours(6, 48)
th = {k: jnp.asarray(v) for k, v in pickle.load(open(src, 'rb'))['theta'].items()}
np.savez(dst, L=288, nup=126, nho=162, nk=np.arange(288), nb=nb, shell=shell, U=12.0, **kernel_params(sr.p_of(th)[0]))
print('wrote', dst)
