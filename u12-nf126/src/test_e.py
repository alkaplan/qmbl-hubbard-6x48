import os as _os; _H = _os.path.dirname(_os.path.abspath(__file__))
import sys, time; sys.path.insert(0, _os.path.join(_H, '..', 'src')); sys.path.insert(0, _os.environ.get('QMBL_VERIFIER', _os.path.join(_H, '..', '..', '..', 'verifier')))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np, netket as nk
from fort10 import read_fort10
from stripe_state import build, make_params
from qrec_verify import hamiltonians as Hm
f10 = read_fort10('fortran_repro/fort.10')
p = make_params(f10)
lx, ly, nu, nd = 6, 48, 126, 126
hi, H, g = Hm.hubbard(lx, ly, nu, nd, 12.0)
logpsi = build(lx, ly, nu, nd)
x = hi.random_state(jax.random.PRNGKey(0), 4)
print(x.shape, x.dtype, logpsi(p, x))
t = time.time(); xs, mels = H.get_conn_padded(np.asarray(x)); print('conn', xs.shape, time.time()-t)
