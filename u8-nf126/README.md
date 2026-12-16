# Stripe Slater-Jastrow-backflow for QMBL Hubbard/rectangular-6x48_288_P_126_8

A variational state for the 6x48 periodic Hubbard model at U = 8 with 126 + 126 electrons (QMBL Open Problems
instance `Hubbard/rectangular-6x48_288_P_126_8`), and the code that optimised and measured it.

**State.** The published VarBench VMC-stripes state for this instance (a particle-hole Slater determinant with
density and spin Jastrows and backflow, reproduced here from first principles: Fortran VMC -0.748350(40) against
the published -0.748340(31)), refined with minimum-step stochastic reconfiguration (minSR) on one T4 for about
777 steps over several resumed runs:
- free orbital coefficients `z` (576 x 288);
- Jastrows `w`, `u` reduced to period-16 stripe classes (translation-invariant along the 6-axis, period 16 along the 48-axis);
- backflow `back`, then site-dependent backflow `back_site`, `b4_site` in the same classes (the last 300 steps, `--site-backflow`).

log psi is evaluated by CUDA kernels with cached rank-k determinant updates (`gpu_kernels/hubkern`).

**Verifier results** (QMBL verifier 922cbd9e751712b2247d7328967ea5c1f32ec582, unmodified; one H100 per run;
131072 samples, 64 chains each; state_hash `bc4a4961059d586a`):

| measurement | E_total | E/site |
|---|---|---|
| seed 1, default sampler | -215.7435(144) | -0.7491094(499) |
| seed 3, default sampler | -215.7387(169) | -0.7490929(586) |
| `combine` | -215.7415(109) | -0.7491025(380) |

The previous best variational energy on qmbl.org is the VarBench VMC-stripes record, -0.7483403(313). The combined
value is 7.62e-4 per site (0.2195 total) below it, 15.5 combined sigma. The projected FN-GFMC value (-0.7539792)
lies below this energy, so `combine` reports `claim_ready` with two default-sampler runs. Gate warnings: on both
runs the modes gate warns (1 of 64 chains about 1.1 above the median log|psi|, weight 0.145 and 0.124); every other
gate, including tails (Hill index 3.07 and 3.30), passes. This is a local official-verifier result awaiting
QMBL's own rerun.

Score cards, logs, the `combine` output and the `logpsi-check` output are in `state/verifier_runs/`.

## Files

- `score_s1.json`, `score_s3.json`, `combine.json`: the two official score cards and `op_verify.py combine`
  (also in `state/verifier_runs/`, with the run logs).
- `state/host_state.py`, `state/sjb.py`, `state/run10_full.npz`: the scored verifier state
  (`state/host_state.py:build`, framework `python`) and its parameters, sha256
  `fd6db5a242b28246b5b246df795159eb0c3c14dbce10f3e4e48668ce8d5d2885`. `host_state.py` finds `gpu_kernels/` next to `state/`.
- `state/logpsi_configs.npz`, `state/logpsi_check.txt`: 96 configurations (64 equilibrated, 32 random) and the
  `op_verify.py logpsi-check` output for them (`scripts/logpsi_configs.py`).
- `state/sr_checkpoint_run10.npz`, `state/sr_run10_log.txt`, `state/run10_vmc_log.txt`: the reduced minSR checkpoint,
  the log of its last 300 steps, and a long fp64 VMC of the final state (-0.749065(33), 1024 walkers x 200 samples).
- `gpu_kernels/`: CuPy/CUDA kernels for sampling, local energy, O_k and cached log psi (`hubkern/`).
- `stripes/sr_gpu.py`: GPU minSR; `stripes/eval_vmc.py`: long fp64 VMC; `stripes/record_6x48_U8_N126.npz` and
  `stripes/fortran_samples_N126.txt.gz`: the published record parameters and Fortran samples used to seed walkers.

## Reproduce

```bash
git clone https://github.com/alkaplan/qmbl-hubbard-6x48 && R=$PWD/qmbl-hubbard-6x48/u8-nf126
git clone https://github.com/quantum-many-body-leaderboard/verifier && cd verifier && git checkout 922cbd9e751712b2247d7328967ea5c1f32ec582
uv venv -p 3.13 .venv && . .venv/bin/activate
uv pip install -r requirements.txt "jax[cuda12]==0.8.3" cupy-cuda12x
curl -sO https://qmbl.org/api/i/Hubbard/rectangular-6x48_288_P_126_8.json

# one official measurement (one H100: about 1.5 h)
XLA_PYTHON_CLIENT_PREALLOCATE=false QMBL_HUBKERN=QMBL_HUBBARD=$R/gpu_kernels \
python op_verify.py score --instance-file rectangular-6x48_288_P_126_8.json --state python:$R/state/host_state.py:build \
    --params $R/state/run10_full.npz --seed 1 --max-hours 4 --out score_s1.json
python op_verify.py logpsi-check --instance-file rectangular-6x48_288_P_126_8.json \
    --state python:$R/state/host_state.py:build --params $R/state/run10_full.npz --configs $R/state/logpsi_configs.npz

# continue the optimisation from the checkpoint (one T4: about 14 s per step at 1024 walkers)
cd $R/stripes && python sr_gpu.py --npz record_6x48_U8_N126.npz --samples fortran_samples_N126.txt.gz \
    --init ../state/sr_checkpoint_run10.npz --site-backflow --out run
```

The code was written, and the state optimised and measured, by Devin (Cognition AI). Alex Kaplan set the goal and
approved the release.

Licence: Apache-2.0 (code and checkpoint), see the repository's LICENSE.
