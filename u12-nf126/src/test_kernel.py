import os as _os; _H = _os.path.dirname(_os.path.abspath(__file__))
import sys, time; sys.path.insert(0, _os.path.join(_H, '..', 'src')); sys.path.insert(0, _os.path.join(_H, '..', '..', 'gpu_kernels'))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from fort10 import read_fort10
from stripe_state import make_params, build, neighbours
from fastvmc import FastVMC
from hubkern.stripe import StripeKernel
f10 = read_fort10(_os.path.join(_H, '..', 'fortran', 'fort.10')); p = make_params(f10)
nb, shell = neighbours(6, 48)
P = dict(L=288, nup=126, nho=162, nb=nb, shell=shell)
K = StripeKernel(P, U=12.0)
kp = dict(z=np.asarray(p["Z"]), w=np.asarray(p["V"]), u=np.asarray(p["Vz"]), back=np.asarray(p["back"]))
rng = np.random.default_rng(0); B = 512
x = np.zeros((B, 576), np.int8)
for b in range(B):
    x[b, rng.choice(288, 126, replace=False)] = 1; x[b, 288 + rng.choice(288, 126, replace=False)] = 1
t = time.time(); X = K.sample(kp, x, 50, jax.random.PRNGKey(0)); print('50 sweeps', time.time() - t)
t = time.time(); E = K.eloc(kp, X); print('eloc', time.time() - t, E.mean())
lp = build(6, 48, 126, 126)
l1 = np.asarray(jax.jit(lp)(p, jnp.asarray(X[:8]))); l2 = np.asarray(K.logpsi(kp, X[:8]))
print('logpsi diff', (l1 - l2)[:4])
F = FastVMC(6, 48, 126, 126, 12.0)
st = jax.vmap(F.init_one, in_axes=(None, 0))(p, jnp.asarray(X[:8]))
print('eloc mine', np.asarray(jax.vmap(F.eloc_one, in_axes=(None, 0))(p, st))[:4], 'theirs', E[:4])
t = time.time(); X = K.sample(kp, X, 100, jax.random.PRNGKey(1)); E = K.eloc(kp, X); print('100 more sweeps', time.time() - t, E.mean(), E.std() / np.sqrt(B))
