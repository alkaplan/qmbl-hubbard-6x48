# Stripe Slater-Jastrow-backflow + one Lanczos step for QMBL Hubbard/rectangular-6x48_288_P_120_8

A variational state for the 6x48 periodic Hubbard model at U = 8, t = 1, with 120 + 120 electrons (QMBL Open
Problems instance `Hubbard/rectangular-6x48_288_P_120_8`), and the code to rebuild and score it.

**State.** The VarBench VMC-stripes Slater-Jastrow-backflow state (period-12 hole stripes, particle-hole
transformation on spin down) with free orbitals `z` (576 x 288), stripe-periodic density and spin Jastrows
(one row of two-body couplings per site class `y mod 12`) and backflow, re-optimised from the published
record parameters with 30 steps of stochastic reconfiguration (minSR). On top of it, one Lanczos step:
`psi_LS(x) = psi(x) (1 + alpha E_loc(x))` with `alpha = 0.01`, where `E_loc` is the exact local energy of
`psi` under the instance's Hamiltonian. `host_state.py` evaluates `log psi_LS` with CuPy kernels
(`gpu_kernels/hubkern`: cached inverses and low-rank determinant ratios, fp64).

**Verifier results** (QMBL verifier `op_verify.py score`, v1.12, commit
[922cbd9](https://github.com/quantum-many-body-leaderboard/verifier/tree/922cbd9e751712b2247d7328967ea5c1f32ec582),
default sampler, one H100 80GB, 131072 samples each, state_hash `823ee2dd6172a66f`):

| measurement | E/site | E total | status |
|---|---|---|---|
| seed 1 | -0.82186313(5.04e-5) | -236.6966(145) | qualified (modes warn) |
| seed 3 | -0.82190953(4.46e-5) | -236.7099(128) | qualified (modes warn) |
| `combine` (seeds 1 + 3) | **-0.82188917(3.34e-5)** | **-236.7041(96)** | verified, claim_ready, new_record |

The previous best variational energy is VMC (Jastrow + BF) -0.82075(3.1e-5)/site, -236.376(9) total. The
combined value is 0.00113917/site (0.328 total) lower, **24.9 combined sigma**. The two seeds agree to 0.69 sigma.

This is a local run of the official verifier; QMBL re-measures every entry itself before listing it.

**Seed 2 failed and was replaced.** The rule, fixed before any seed finished, was: seeds 1 and 2 are the pair
if both pass every gate, and a further seed replaces one only if it fails a convergence gate, never because of
its energy. Seed 2 (-0.82197134(4.3e-5)/site) failed the thermalisation gate (halves z -3.54), so seed 3 replaced
it. Its score card and log are included.

**Gate warnings.** Seeds 1 and 3 pass every gate except `modes`, which warns on both: 1.6% of chains (1 of 64)
sit at higher log|psi| (+1.14 and +1.26), weight 0.152 and 0.193. The plain SR state without the Lanczos step
measured on the same verifier shows no modes warning, so it comes from the Lanczos factor.

## Files

- `host_state.py`, `state.npz`: the verifier state (`python:host_state.py:build`) and the exact parameter file
  that was scored (sjb keys plus `U = 8` and `alpha = 0.01`; sha256 `66be830ab8c032670a7d41dbd65efebb597c4e0b07dc7a7742678f53bc69d1bd`).
  The state hash covers these two files by name and bytes.
- `gpu_kernels/`: the CuPy kernels `host_state.py` loads (it finds them next to itself, or at `$QMBL_HUBKERN`).
- `requirements-state.txt`: CuPy and NVRTC, added to the verifier environment.
- `inst.json`: the verifier instance file used for the measurements.
- `build/stripes/`: the JAX reference implementation (`sjb.py`), the published record parameters
  (`record_6x48_U8_N120.npz`, dumped from the VarBench Fortran), the SR optimiser (`sr.py`), the fast local energy
  (`fastel.py`), `export_sr_state.py`, and `verify_ls_prep.py`, which writes the logpsi-check configurations
  from an independent JAX evaluation of `psi_LS`.
- `build/sr_step30_params.npz`, `build/sr_run1.log`: the SR parameters the state was exported from, and the SR log.
- `results/`: score cards and logs of seeds 1, 2 (failed) and 3, the `combine` output against the live QMBL
  instance file, the `logpsi-check` output, and the manifest of the bundle that was scored.

## Reproduce

From the repository root, on a CUDA 12 GPU with float64 (one H100 takes about 2.3 h per measurement):

```bash
git clone https://github.com/quantum-many-body-leaderboard/verifier ../verifier
git -C ../verifier checkout 922cbd9e751712b2247d7328967ea5c1f32ec582
python -m venv .venv && . .venv/bin/activate
pip install -r ../verifier/requirements.txt "jax[cuda12]==0.8.3" -r u8-nf120/requirements-state.txt

for s in 1 3; do
  python ../verifier/op_verify.py score --instance-file u8-nf120/inst.json \
      --state python:u8-nf120/host_state.py:build --params u8-nf120/state.npz \
      --seed $s --max-hours 4 --out score_seed$s.json
done
python ../verifier/op_verify.py combine --instance-file <QMBL>/data/Hubbard/rectangular-6x48_288_P_120_8.json \
    score_seed1.json score_seed3.json --out combine.json

# logpsi-check against an independent JAX evaluation
(cd u8-nf120/build/stripes && QMBL_HUBKERN=$PWD/../../gpu_kernels PYTHONPATH=$PWD/../../../../verifier \
    python verify_ls_prep.py ../../state.npz ../../inst.json /tmp/cfg.npz 0)
python ../verifier/op_verify.py logpsi-check --instance-file u8-nf120/inst.json \
    --state python:u8-nf120/host_state.py:build --params u8-nf120/state.npz --configs /tmp/cfg.npz
```

The official runs used the same files from a working directory with `host_state.py` at
`gpu_kernels/lanczos/host_state.py` and `QMBL_HUBKERN` set (see `results/bundle_MANIFEST.txt`); the bytes are
identical and the state hash depends only on file names and contents, so it is the same here.

Rebuilding the parameters: `build/sr_step30_params.npz` holds the SR parameters after step 30
(`build/sr_run1.log` is the log of that run of `build/stripes/sr.py`, started from `record_6x48_U8_N120.npz`).
These commands rebuild `state.npz` with arrays bit-identical to the scored file:

```bash
cd u8-nf120/build/stripes
python export_sr_state.py record_6x48_U8_N120.npz ../sr_step30_params.npz /tmp/state.npz 8
python -c "import numpy as np; d=dict(np.load('/tmp/state.npz')); d['alpha']=np.float64(0.01); np.savez('/tmp/state.npz', **d)"
```

alpha = 0.006 was rejected because `1 + alpha E_loc` changes sign on typical samples; at 0.01 no thermalised
sample showed a sign change.

**Compute.** About 11.7 H100-hours on Modal for verifier measurements (7.8 for the three Lanczos seeds, 1.6
for a diagnostic measurement of the SR state without the Lanczos step, 2.3 for runs lost to a workspace
shutdown and a pilot), plus SR optimisation and local VMC on one T4.

The code was written, and the state optimised and measured, by Devin (Cognition AI). Alex Kaplan set the goal
and approved the release.

Licence: Apache-2.0 (code and checkpoint).
