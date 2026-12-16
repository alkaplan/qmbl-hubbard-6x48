import os as _os; _H = _os.path.dirname(_os.path.abspath(__file__))
import sys, time, argparse; sys.path.insert(0, _os.path.join(_H, '..', 'src'))
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from fort10 import read_fort10
from stripe_state import make_params
from fastvmc import FastVMC
ap = argparse.ArgumentParser()
ap.add_argument('--fort10', default=_os.path.join(_H, '..', 'fortran', 'fort.10'))
ap.add_argument('--chains', type=int, default=256); ap.add_argument('--burn', type=int, default=30)
ap.add_argument('--sweeps', type=int, default=200); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='vmc_e.npy')
a = ap.parse_args()
p = make_params(read_fort10(a.fort10))
F = FastVMC(6, 48, 126, 126, 12.0)
B, L = a.chains, 288
rng = np.random.default_rng(a.seed)
x = np.zeros((B, 576), np.int8)
for b in range(B):
    x[b, rng.choice(L, 126, replace=False)] = 1; x[b, L + rng.choice(L, 126, replace=False)] = 1
init = jax.jit(jax.vmap(F.init_one, in_axes=(None, 0)))
refresh = jax.jit(jax.vmap(F.refresh_one, in_axes=(None, 0)))
eloc = jax.jit(jax.vmap(F.eloc_one, in_axes=(None, 0)))

@jax.jit
def sweep(p, st, key):
    def body(st, k):
        st, acc = jax.vmap(F.step_one, in_axes=(None, 0, 0))(p, st, jax.random.split(k, B))
        return st, acc.mean()
    st, acc = jax.lax.scan(body, st, jax.random.split(key, L))
    return st, acc.mean()

st = init(p, jnp.asarray(x)); key = jax.random.PRNGKey(a.seed)
E = []; t0 = time.time()
for it in range(a.burn + a.sweeps):
    key, k = jax.random.split(key)
    st, acc = sweep(p, st, k)
    st = refresh(p, st)
    if it >= a.burn:
        e = np.asarray(eloc(p, st)); E.append(e)
        Ea = np.array(E)
        if len(E) % 10 == 0:
            bm = Ea.mean(1); n = len(bm)
            print(f"{it} acc {float(acc):.3f} E {Ea.mean():.4f} +- {bm.std()/np.sqrt(n):.4f} (naive) var {Ea.var():.2f} {time.time()-t0:.0f}s", flush=True)
            np.save(a.out, Ea)
    elif it % 10 == 0:
        print(it, 'burn acc', float(acc), 'E', float(np.asarray(eloc(p, st)).mean()), f"{time.time()-t0:.0f}s", flush=True)
if E:
    np.save(a.out, np.array(E))
