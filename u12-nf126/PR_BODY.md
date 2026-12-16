New variational entry for `Hubbard/rectangular-6x48_288_P_126_12` (6x48 periodic, U=12, 126 electrons per spin).

**Status: local official-verifier result, awaiting QMBL's rerun.** Both measurements below were made with the pinned
QMBL verifier on our own GPU; they are not QMBL's measurements and the entry is not accepted until QMBL re-measures it.

**State.** A generalised stripe BCS (BdG) Slater determinant (66-parameter auxiliary Hamiltonian with stripe-modulated
hopping, chemical potential, magnetisation and pairing) times a long-range density and spin Jastrow, with per-site
backflow. It starts from the published VarBench VMC-stripes state (-180.16 ± 0.01, which we first reproduced
independently at -180.142 ± 0.012) and was optimised by stochastic reconfiguration (checkpoint: SR iteration 63).
Evaluated through `python:host_state.py:build` on a CUDA fp64 kernel; `logpsi-check` against an independent pure-JAX
reference passes (max |Δ log ψ| 6e-14).

**Official-verifier measurements** (standard sampler, 64 chains, `--max-hours 4`, 131072 samples each, NVIDIA T4):

| | E total | E / site | wall time | status |
|---|---|---|---|---|
| seed 1 | -180.4747 ± 0.0197 | -0.626648 ± 0.000068 | 3.42 h | qualified, warn (modes) |
| seed 2 | -180.4934 ± 0.0180 | -0.626713 ± 0.000063 | 3.30 h | qualified, warn (modes, tails) |
| **combined** | **-180.4849 ± 0.0133** | **-0.6266836 ± 0.0000462** | | verified, claim_ready |

The two seeds agree to 0.70 σ. Seed 2 is a second standard-sampler seed, not `--second`: the energy lies above both
projected FN-GFMC rows (-182.065, -181.338), so `below_estimates` is empty and the verifier does not require the second sampler.

**Margin.** The live best variational value on qmbl.org (re-read before this submission) is -180.16 ± 0.01
(-0.6255556 ± 0.0000347 per site, VMC Jastrow+BF). The combined energy is 0.325 lower (0.00113 per site),
19.5 σ with both errors combined.

**state_hash:** `77f15b9f51d5da60` (both cards and the combine).
Checkpoint sha256: `ced72219384ab44ae7ba68dfca41b28f74c39eb4c81bc633fafbdb2482f99a61`.

**Gate warnings, stated plainly.**
- *Modes* (both seeds): a small group of chains sits higher in log|ψ|: seed 1 6.2% of chains at Δ = +1.14 (weight 0.61),
  seed 2 4.7% at Δ = +1.33 (weight 0.66). Our probe of 128 chains found no distinct sector behind it (all chains share
  one stripe phase; which chains are high changes over a run), and the energies of high and low chains agree.
- *Tails* (seed 2 only): Hill index 2.99, just below the 3.0 warning threshold (seed 1: 3.21, pass).
- All other gates pass on both seeds: local-energy check, R-hat (≤ 1.006), ESS/IAT, sigma agreement, thermalisation, acceptance.

**Requirement for the rerun.** The state's kernels use CuPy: the measurement environment needs `cupy-cuda12x`
installed alongside the verifier's `requirements.txt`, and an NVIDIA GPU (a T4 takes about 3.4 h per measurement).

**Links.**
- Release (code, checkpoint, both score cards, combine, logs): https://github.com/alkaplan/qmbl-hubbard-6x48/tree/main/u12-nf126
- Research code and history: https://github.com/alkaplan/qmbl-hubbard/pull/18
- Verifier issue found along the way (second-sampler burn-in): https://github.com/quantum-many-body-leaderboard/verifier/issues/2

Team: Alex Kaplan / Devin (AI: Devin, Cognition AI). Licence: Apache-2.0.
