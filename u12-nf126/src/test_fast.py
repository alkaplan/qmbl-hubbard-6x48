import os as _os; _H = _os.path.dirname(_os.path.abspath(__file__))
import sys, time; sys.path.insert(0, _os.path.join(_H, '..', 'src')); sys.path.insert(0, _os.environ.get('QMBL_VERIFIER', _os.path.join(_H, '..', '..', '..', 'verifier')))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from fort10 import read_fort10
from stripe_state import build, make_params
from fastvmc import FastVMC
from qrec_verify import hamiltonians as Hm
f10 = read_fort10('fortran_repro/fort.10'); p = make_params(f10)
lx, ly, nu, nd = 6, 48, 126, 126
logpsi = jax.jit(build(lx, ly, nu, nd))
F = FastVMC(lx, ly, nu, nd, 12.0)
rng = np.random.default_rng(1)
x = np.zeros((1, 576), np.int8); x[0, rng.choice(288, 126, replace=False)] = 1; x[0, 288 + rng.choice(288, 126, replace=False)] = 1
st = jax.jit(F.init_one)(p, jnp.asarray(x[0]))
lp = logpsi(p, jnp.asarray(x))[0]
print('init', st['logabs'], st['sgn'], lp)
step = jax.jit(F.step_one)
key = jax.random.PRNGKey(0); nacc = 0
for i in range(400):
    key, k = jax.random.split(key); st, acc = step(p, st, k); nacc += int(acc)
lp = logpsi(p, F.x_of(st)[None])[0]
print('after', nacc, st['logabs'], st['sgn'], lp)
# local energy vs NetKet generic
hi, H, g = Hm.hubbard(lx, ly, nu, nd, 12.0)
xx = np.asarray(F.x_of(st))[None]
xs, mels = H.get_conn_padded(xx)
lps = logpsi(p, jnp.asarray(xs[0])); l0 = logpsi(p, jnp.asarray(xx))[0]
eg = np.sum(mels[0] * np.exp(np.asarray(lps) - complex(l0)))
el = jax.jit(F.eloc_one)(p, st)
print('eloc generic', eg, 'fast', el)
