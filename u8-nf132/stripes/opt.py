"""Minimal-SR optimisation of the general stripe state. eloc/sample are pluggable (the shared GPU kernels, or the
slow NetKet stand-ins below). Jastrows are parametrised per 6x16 supercell site (the record state's symmetry is
T_y^16 and R_x) times displacement: w[i, j] = wr[cell(i), disp(i, j)], then symmetrised."""
import numpy as np, jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from sjb import make_logpsi, extend_params

LX, LY, CY = 6, 48, 16

def supercell_maps(L=288):
    i = np.arange(L); x, y = i // LY, i % LY
    cell = x * CY + y % CY
    disp = ((x[None] - x[:, None]) % LX) * LY + (y[None] - y[:, None]) % LY
    return jnp.asarray(cell), jnp.asarray(disp)

CELL, DISP = supercell_maps()

def expand(theta):
    def J(r):
        m = r[CELL[:, None], DISP]
        return 0.5 * (m + m.T)
    return {"z": theta["z"], "w": J(theta["wr"]), "u": J(theta["ur"]),
            "back_site": theta["back_site"], "b4_site": theta["b4_site"]}

def theta_from_record(P, params):
    p = extend_params(P, params)
    reps = np.array([np.where(np.asarray(CELL) == c)[0][0] for c in range(LX * CY)])
    def red(m):
        m = np.asarray(m); out = np.zeros((LX * CY, 288))
        for c, i in enumerate(reps):
            out[c, np.asarray(DISP)[i]] = m[i]
        return jnp.asarray(out)
    return {"z": p["z"], "wr": red(p["w"]), "ur": red(p["u"]),
            "back_site": p["back_site"], "b4_site": p["b4_site"]}

def make_sr(P, eloc, sample, diag_shift=1e-3, lr=0.02, chunk=256, before_grads=None):
    """minSR step: sample(params, X, key) -> X (ns, 2L), eloc(params, X) -> (ns,)."""
    logpsi = make_logpsi(P)
    def lp_real(theta, x):
        return jnp.real(logpsi(expand(theta), x))
    gchunk = jax.jit(lambda theta, X: jax.vmap(lambda x: ravel_pytree(jax.grad(lp_real)(theta, x))[0])(X).astype(jnp.float32))
    def grads(theta, X):
        out = None
        for k in range(0, len(X), chunk):
            g = np.asarray(gchunk(theta, X[k:k + chunk]))
            if out is None:
                out = np.empty((len(X), g.shape[1]), np.float32)
            out[k:k + len(g)] = g
        out -= out.mean(0, dtype=np.float64).astype(np.float32)   # centre on host, in place
        return out
    def step(theta, X, key, lr=lr, diag_shift=diag_shift):
        X = sample(expand(theta), X, key)
        e = jnp.asarray(eloc(expand(theta), X))
        if before_grads is not None:
            before_grads()
        O = jnp.asarray(grads(theta, jnp.asarray(X)))       # (ns, n_params) fp32, uncentred
        ns = len(X)
        m = O.mean(0)
        Om = O @ m
        T = ((O @ O.T) - Om[:, None] - Om[None, :] + m @ m).astype(jnp.float64) / ns
        ec = (e - e.mean()) / np.sqrt(ns)
        y = jnp.linalg.solve(T + diag_shift * jnp.eye(ns), ec)
        dx = ((O.T @ y.astype(jnp.float32) - m * y.sum().astype(jnp.float32)) / np.float32(np.sqrt(ns))).astype(jnp.float64)
        del O
        flat, unravel = ravel_pytree(theta)
        theta = unravel(flat - lr * dx)
        return theta, X, dict(E=float(e.mean()), err=float(e.std() / np.sqrt(ns)), var=float(e.var()),
                              dx=float(jnp.linalg.norm(lr * dx)))
    return step

# ---- slow stand-ins (generic estimator / full-recompute Metropolis), for plumbing tests only ----
def slow_eloc_fn(P, H):
    lp = jax.jit(jax.vmap(make_logpsi(P), in_axes=(None, 0)))
    def eloc(params, X):
        out = []
        for x in np.asarray(X):
            xp, mels = H.get_conn_padded(x)
            l = lp(params, jnp.asarray(np.concatenate([x[None], np.asarray(xp)])))
            out.append(np.real(np.sum(np.asarray(mels) * np.exp(np.asarray(l[1:]) - l[0]))))
        return jnp.asarray(out)
    return eloc

def slow_sample_fn(P, n_sweeps=1, L=288):
    lp = jax.jit(jax.vmap(make_logpsi(P), in_axes=(None, 0)))
    i = np.arange(L); nbr = np.stack([(i // LY) * LY + (i + 1) % LY, ((i // LY + 1) % LX) * LY + i % LY], 1)
    def sample(params, X, key):
        X = np.array(X); rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
        l0 = np.array(np.real(lp(params, jnp.asarray(X))))
        for _ in range(n_sweeps * L):
            s = rng.integers(2, size=len(X)); a = rng.integers(L, size=len(X)); b = nbr[a, rng.integers(2, size=len(X))]
            Y = X.copy(); r = np.arange(len(X))
            ia, ib = s * L + a, s * L + b
            Y[r, ia], Y[r, ib] = X[r, ib], X[r, ia]
            l1 = np.real(np.asarray(lp(params, jnp.asarray(Y))))
            acc = np.log(rng.random(len(X))) < 2 * (l1 - l0)
            X[acc], l0[acc] = Y[acc], l1[acc]
        return jnp.asarray(X)
    return sample

THETA_KEYS = ("b4_site", "back_site", "ur", "wr", "z")          # ravel_pytree (sorted-key) order
JCLS = np.asarray(CELL)[:, None] * 288 + np.asarray(DISP)       # class of w[i, j] -> wr[cell(i), disp(i, j)]

def gpu_grads(K, theta, X, chunk=256):
    """Per-sample d Re log psi / d theta on the StripeKernel's CUDA O_k, flattened in ravel_pytree order:
    CuPy (ns, n_params) fp32."""
    import cupy as cp
    p = {k: np.asarray(v) for k, v in expand(theta).items()}
    out = None
    for k in range(0, len(X), chunk):
        o = K.ok(p, X=X[k:k + chunk], wcls=JCLS, ucls=JCLS)
        o = {"b4_site": o["b4_site"], "back_site": o["back_site"], "ur": o["u"], "wr": o["w"], "z": o["z"]}
        g = cp.concatenate([o[n].reshape(len(o[n]), -1).astype(cp.float32) for n in THETA_KEYS], 1)
        if out is None:
            out = cp.empty((len(X), g.shape[1]), cp.float32)
        out[k:k + len(g)] = g
        del o, g
    return out

def make_sr_gpu(K, sample, diag_shift=1e-2, lr=0.01, chunk=256):
    """minSR step entirely on the GPU: StripeKernel sampling, E_loc and O_k; O stays on the device."""
    import cupy as cp
    def step(theta, X, key, lr=lr, diag_shift=diag_shift):
        X = sample(expand(theta), X, key)
        e = cp.asarray(K.eloc({k: np.asarray(v) for k, v in expand(theta).items()}, X))
        O = gpu_grads(K, theta, X, chunk)
        ns = len(X)
        O -= O.mean(0, keepdims=True)
        T = (O @ O.T).astype(cp.float64) / ns
        ec = (e - e.mean()) / np.sqrt(ns)
        y = cp.linalg.solve(T + diag_shift * cp.eye(ns), ec)
        dx = cp.asnumpy((O.T @ y.astype(cp.float32)) / np.float32(np.sqrt(ns))).astype(np.float64)
        del O, T
        cp.get_default_memory_pool().free_all_blocks()
        flat, unravel = ravel_pytree(theta)
        theta = unravel(flat - lr * jnp.asarray(dx))
        en = cp.asnumpy(e)
        return theta, X, dict(E=float(en.mean()), err=float(en.std() / np.sqrt(ns)), var=float(en.var()),
                              dx=float(np.linalg.norm(lr * dx)))
    return step
