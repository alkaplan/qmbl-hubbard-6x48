# hubkern: CUDA kernels for Hubbard VMC (T4)

Raw CUDA (`hubkern/kernels.cu`, compiled at runtime by CuPy/NVRTC) plus thin Python wrappers.

| kernel | what it does |
|---|---|
| `sj_sweep` | Metropolis sweeps for a Slater-Jastrow state, one warp per walker. Nearest-neighbour single-electron hops; determinant ratio = row of Phi times column of A^-1 (warp dot product); Sherman-Morrison rank-1 inverse update on acceptance; Jastrow field T = V n updated in O(L). |
| `sj_measure` | Local energy (all hops in `hnbr`/`hamp`, any t, t'), log\|psi\|, sign, occupations and optional dlog psi/dPhi, from a fresh inverse. |
| `sj_sweep_measure` | Fused sweep + measure: one O(N^3) inverse per walker per call, the measurement reuses the updated inverse. Used by SR. |
| `batched_slogdet` | sign/log\|det\| of many n<=32 matrices, one warp per matrix (LU, partial pivoting); takes CuPy or any DLPack array (JAX). |

Wavefunction: psi(x) = det Phi_up[R_up] det Phi_dn[R_dn] exp(-1/2 sum_ij V_ij n_i n_j - g D),
V_ij = v[class(i,j)] (displacement classes), D = double occupancy. Row order follows the occupation
basis (electrons sorted by site, Jordan-Wigner per spin), so amplitudes and signs match a standard
second-quantized code. `REAL=double|float`, `NMAX` = max electrons per spin (compiled per size, <= 32).

## Setup
```
pip install cupy-cuda12x nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12 scipy pytest   # driver >= 525
cd gpu_kernels && python -m pytest -q tests/        # 24 tests, ~20 s on a T4
```

## Use
```python
from hubkern import Lattice, SlaterJastrowGPU
from hubkern.sj import uhf_orbitals
from hubkern.opt import sr_step, evaluate
lat = Lattice(6, 6, pbc=True, tp=0.0)                  # square_36_P_12_4
m = SlaterJastrowGPU(lat, 12, 12, U=4.0, nwalkers=4096, dtype="double")
pu, pd, _ = uhf_orbitals(lat, 12, 12, 4.0)
p = m.get_params(); p[:432] = pu.ravel(); p[432:864] = pd.ravel(); m.set_params(p)
m.init_walkers(); m.sweep(30)
for it in range(300): sr_step(m, lr=0.05, max_norm=0.3)
print(evaluate(m))                                     # (E/site, err/site)
out = m.sweep_measure(2)                               # dict: eloc, logpsi, sign, occ, O (B x nparams)
```
`m.pos` (B, 2, NMAX) int32 holds walker positions and `out["occ"]` (B, 2, L) int8 the occupations,
so the sampler can feed configurations to an external (e.g. JAX backflow) log-psi.

## Correctness (tests/)
- E_loc and log\|psi\| per walker vs brute-force enumeration (occupation basis, JW signs): 4x4 PBC,
  4x4 t'=-0.3, 4x4 OBC, 3x4 with N_up != N_dn; agreement 1e-9.
- dlog psi/dp vs central finite differences for orbitals, Jastrow classes and g.
- VMC mean energy vs exact <H> of the same state (double and float), within 4 sigma.
- Sampled distribution vs exact |psi|^2 (chi^2) on 2x3.
- Fused kernel vs separate sweep/measure.
- batched_slogdet vs numpy (n = 1..32, float/double, singular matrices, JAX input via DLPack).

## T4 numbers (`bench/bench_vmc.py`, B = 8192 walkers, UHF orbitals)
| system | dtype | moves/s | E_loc/s | E_loc + dlogpsi/s | fused 2 sweeps + E_loc + dlogpsi, samples/s |
|---|---|---|---|---|---|
| 6x6, 12+12 | double | 29-36 M | 0.9-1.0 M | 0.37 M | 0.38 M |
| 6x6, 12+12 | float | 65-177 M | 1.4-3.0 M | 0.3-0.75 M | 0.53 M |
| 8x8, 28+28, t'=-0.2 | double | 25 M | 0.22 M | 0.12 M | 0.09 M |
| 8x8, 28+28, t'=-0.2 | float | 35-50 M | 0.5-0.6 M | 0.2 M | 0.17 M |
| 16x4, 28+28 | double | 32 M | 0.24 M | 0.13 M | 0.09 M |
| 16x4, 28+28 | float | 94 M | 0.73 M | 0.21 M | 0.17 M |
Ranges are run-to-run spread (T4 clocks). The T4 has 1/32-rate FP64, so float is the fast path for
sampling; use double for final energies.

`batched_slogdet` (`bench/bench_slogdet.py`) is **slower** than cuBLAS batched LU
(`cupy.linalg.slogdet`) and `jnp.linalg.slogdet` on the T4 (e.g. n=24, 262k matrices, fp32:
62 ms vs 30 ms cupy vs 54 ms jax; n=12: 31 ms vs 7 ms). Prefer cuBLAS/JAX for generic slogdets; this
kernel is only useful when the determinant must be fused into another warp-level kernel.

## SR on square_36_P_12_4 (`bench/sr_square36.py`)
Slater-Jastrow (unrestricted orbitals + translation-classed density Jastrow + Gutzwiller), 4096 walkers x 4
measurements per step, fp64: converges to about -1.172 E/site in ~100 SR steps (~20 s) from UHF (-1.0634).
The current bar is -1.18340 (VAFQMC), so backflow / projection on top of this sampler is still needed.

## 6x48 stripe backflow state (`bfph.cu`, `stripe.py`)

GPU E_loc and Metropolis sampling for the VarBench stripe Slater-Jastrow-backflow state (one 288x288
particle-hole determinant, nn backflow, density + spin Jastrow), in the `stripes/sjb.py` NetKet conventions:

```python
from hubkern.stripe import StripeKernel
K = StripeKernel(P)                       # P = sjb.load_npz(...): L, nb, shell (+ nup, nho, nk)
E = K.eloc(params, X)                     # (B,) fp64, H = -t sum c^dag c + U sum n_up n_dn
X = K.sample(params, X0, n_sweeps, key)   # 1 sweep = 2L proposals
lp = K.logpsi(params, X)                  # complex, equals sjb.make_logpsi
```

`params = {z, w, u, back}` or `{z, w, u, back_site (L,4,3), b4 (L,)}` (per-site backflow); `z`, `w`, `u` are dense.
Per walker the kernel keeps `W = z A^-1` (2L x L); a hop changes k <= 16 rows, so its ratio is a k x k
determinant of `coef . W[rows, labels]`, and an accepted hop updates W by a rank-k Woodbury step.

Correctness: E_loc vs the Fortran on the 400 Nf=132 record samples 5e-9/site (the sample file's precision),
log|psi| 1e-11, phase exact; random states (shell and per-site backflow) vs a dense numpy reference
with the second-quantised H to 1e-8 relative; sampler chi^2 vs |psi|^2; Woodbury drift after 2000 steps 2e-11.

T4, record state (L = 288, B = 600-1200):

| | fp64 | fp32 |
|---|---|---|
| E_loc (from cached W) | 15.9k samples/s | 37.7k samples/s (2e-6/site) |
| W from scratch (A, inv, z A^-1) | 745 /s | 1.6k /s |
| Metropolis proposals | 613k /s (36k accepts/s) | 1.35M /s |
| sweeps (576 proposals) per walker | 1.06k /s | 2.35k /s |

fp32 Woodbury updates drift (1e-2 relative in W after ~130 accepts), so `sample` refreshes W every 4 sweeps in
fp32; use fp64 for the verifier path.

### Verifier logpsi with a configuration cache (`hubkern/vcache.py`)

The verifier's NetKet sampler calls `logpsi` on 64 one-move proposals at a time (~3.8e7 calls for 131072
samples), and the generic E_loc check calls it on every connected configuration.  `CachedLogpsi` evaluates
each query as a rank-k update of the nearest cached configuration (<= 8 changed orbitals, <= 24 changed rows):

```python
from hubkern.vcache import CachedLogpsi
f = CachedLogpsi(StripeKernel(P), params)   # one instance per parameter set
lp = f(X)                                   # (N,) complex128, same value/phase convention as sjb logpsi
```

* Every query is remembered (key = config bytes); exact repeats return the stored value.
* A remembered configuration becomes a parent (W built by one Woodbury step from its own parent) only
  when a later query is nearest to it, so accepted Metropolis moves cost one rank-k update.
* Parents are rebuilt from scratch after 200 chained updates, or when their parent was evicted; queries far
  from everything cached are rebuilt from scratch in a greedy cover (most unresolved neighbours first).

Record state (Nf=132, U=8), 64 chains, hop/exchange proposals, fp64 on the T4
(`bench/bench_vcache.py stripes/ 1500`):

| | value |
|---|---|
| throughput | 11.3k logpsi/s (5.7 ms per 64-config call; dense JAX: 1.5k/s) |
| 131072-sample verifier run, estimated | ~1 h (dense JAX ~7 h) |
| from-scratch rebuilds | 124 of 96k queries (64 are the initial chains) |
| chain logpsi after 1500 steps vs from scratch | 2.3e-12 relative, phase exact |

### SR log-derivatives O_k (`StripeKernel.ok`)

`K.ok(params, X=None, ok_dtype="float", wcls=None, ucls=None)` returns per-sample `d Re log psi / d params` in
the params pytree (z, w, u, back or back_site + b4/b4_site; CuPy arrays, zero-copy into JAX via DLPack).
With `X=None` it uses the current walkers, so `K.sample(..., n_samples, thin, on_sample=fn)` hands `fn(i, O)`
the O_k of every recorded state without rebuilding A.  `wcls`/`ucls` (L, L) int class maps return exact
per-class sums (B, K) instead of (B, L, L).

* dz from `Ainv = z^+ W` (one GEMM per sample, fp32 by default), then a scatter over the <= 5 rows that use
  each z row; backflow derivatives are `W[zrow, r]` entries.
* Checked against central finite differences of the dense reference for every key (shell and per-site
  backflow); fp32 Ainv gives ~1e-7 absolute error on dz.

Record state, T4 (`bench/bench_ok.py`): fp32 Ainv 10.3k samples/s (B=256), 11.4k/s with Jastrow classes
(B=512); fp64 1.5k/s (fp64 GEMM bound).  `jax.vmap(jax.grad(sjb logpsi))`: 1.3k/s at B=256, out of memory
at B=1024.

### Lanczos-step local energy (`StripeKernel.eloc_lanczos`)

`els, e0, g = K.eloc_lanczos(params, X, alpha)` (fp64; `alpha` scalar or array) gives the local energy of
`psi_LS(x) = psi(x) (1 + alpha E_loc(x))`, i.e. `logpsi_LS = logpsi + log(1 + alpha E_loc)`:

    E_LS(x) = [E_loc(x) + alpha (H_xx E_loc(x) + sum_x' H_xx' psi(x')/psi(x) E_loc(x'))] / (1 + alpha E_loc(x))

`g` is the alpha-independent bracket, so any number of alphas cost one evaluation.  Every `E_loc(x')` comes from
the walker's `W(x)`: kernel `bf_child_eloc` (one warp per child, compiled with KMAX=40) evaluates each
two-hop ratio `psi(x'')/psi(x)` as one determinant over the rows changed relative to x, in the ordered basis
(labelled det x child parity, Jordan-Wigner sign of the second hop).  `child_eloc(m, pidx, codes)` exposes the
same kernel for arbitrary children of cached configurations (verifier proposals).

Checked against brute-force `psi_LS` local energies of the dense reference (shell and per-site backflow).
T4, Nf=132 record state (`bench/bench_lanczos.py`): ~730 one-hop children per sample, 3.9k child E_loc/s
(~2.8M two-hop fp64 determinant ratios/s) = 5.5 E_LS samples/s.  A 131072-sample measurement is ~6.5 h on the T4,
fp64-bound; an H100 (~60 vs 0.25 TFLOP/s fp64) should bring it to minutes.
