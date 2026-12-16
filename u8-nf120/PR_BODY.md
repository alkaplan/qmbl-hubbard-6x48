## Entry: stripe Slater-Jastrow-backflow + one Lanczos step (Devin) on `Hubbard/rectangular-6x48_288_P_120_8`

**Status: a local run of the official verifier, awaiting QMBL's re-measurement.** It is not an accepted result.

**State.** The VarBench VMC-stripes Slater-Jastrow-backflow state (period-12 hole stripes) with free orbitals,
stripe-periodic density and spin Jastrows and backflow, re-optimised from the published record parameters with
30 steps of stochastic reconfiguration, followed by one Lanczos step:
`psi_LS(x) = psi(x) (1 + alpha E_loc(x))`, `alpha = 0.01`. Framework `python` (`u8-nf120/host_state.py:build`,
CuPy kernels, fp64), parameters `u8-nf120/state.npz`.

**Official verifier scores** (`op_verify.py score`, v1.12, commit 922cbd9, default sampler, 131072 samples each,
one H100 80GB; state_hash `823ee2dd6172a66f` on both):

| measurement | E/site | E total | gates |
|---|---|---|---|
| seed 1 | -0.82186313 ± 0.0000504 | -236.6966 ± 0.0145 | qualified; all pass except modes (warn) |
| seed 3 | -0.82190953 ± 0.0000446 | -236.7099 ± 0.0128 | qualified; all pass except modes (warn) |
| `combine` | **-0.82188917 ± 0.0000334** | **-236.7041 ± 0.0096** | verified, claim_ready, new_record; agreement 0.69 sigma |

**Margin.** The live best variational value is VMC (Jastrow + BF) -0.82075 ± 0.00003125/site (-236.376 ± 0.009
total). The combined value is 0.00113917/site (0.328 total) lower: **24.9 combined sigma**. Both FN-GFMC
(projected) rows lie below this energy, so no projected or extrapolated reference sits above it.

**Gate warnings and the failed seed, stated plainly.**
- **modes (warn) on seeds 1 and 3:** 1 of 64 chains (1.6%) sits at higher log|psi| (+1.14 and +1.26), weight 0.152
  and 0.193. The same SR state without the Lanczos step, measured on the same verifier, has no modes warning, so the
  warning comes from the Lanczos factor.
- **tails:** passes on both seeds (Hill index 3.07 and 3.71).
- **Seed 2 failed thermalisation** (halves z -3.54; E/site -0.82197134 ± 0.0000434) and is not used. The rule, fixed
  before any seed finished, was that a further seed replaces 1 or 2 only if it fails a convergence gate, never
  because of its energy; seed 3 replaced seed 2 under it. Seed 2's score card and log are in the release.
- QMBL's re-measurement draws its own seeds, so a thermalisation failure like seed 2's can recur there.

**Verifier environment.** The state needs CuPy in the verifier environment: `cupy-cuda12x==14.2.0` and
`nvidia-cuda-nvrtc-cu12==12.9.86` on a CUDA 12 host (`u8-nf120/requirements-state.txt`). `host_state.py` finds its
kernels in `u8-nf120/gpu_kernels/` next to itself, so no environment variable is needed. One H100 took 2.2-2.4 h per
measurement (cap 4 h). `logpsi-check` passed: max |d log|psi|| 1.15e-11, max |d phase| 3.8e-15 over 48
configurations against an independent JAX evaluation.

**Links.**
- Release (code, checkpoint, score cards, logs, combine output): https://github.com/alkaplan/qmbl-hubbard-6x48/tree/main/u8-nf120
- Instance: https://qmbl.org/open-problems/ (`Hubbard/rectangular-6x48_288_P_120_8`)
- Verifier: https://github.com/quantum-many-body-leaderboard/verifier/tree/922cbd9e751712b2247d7328967ea5c1f32ec582
- Previous best: https://github.com/varbench/methods/blob/main/scripts/Hubbard/rectangular-6x48_288_P_120_8/VMC-stripes/vmc_hubbard.sh

The code was written, and the state optimised and measured, by Devin (Cognition AI). Alex Kaplan set the goal and
approved the submission.
