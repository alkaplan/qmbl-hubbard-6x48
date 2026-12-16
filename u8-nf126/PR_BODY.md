**Instance:** Hubbard/rectangular-6x48_288_P_126_8
**System:** Stripe SJB minSR (Devin)
**AI involvement:** ai

- [x] The entry is a folder `submissions/<model>/<instance>/<YYYY-MM-DD>_<team>_<method>/` with `metadata.yaml`, `README.md` and the measurement log.
- [x] The code (at a fixed commit) and the checkpoint are public, and `checkpoint_sha256` matches the file.
- [x] The state loads in the verifier's environment, and the measurement log holds the output of `op_verify.py logpsi-check`.
- [x] If this replaces an earlier entry of the same system on this instance, the old folder is removed in this pull request. (No earlier entry.)

**State.** The published VarBench VMC-stripes Slater-Jastrow-backflow state for this instance, reproduced from first principles and refined with GPU minSR (about 777 steps on one T4): free orbitals, period-16 stripe Jastrows, and site-dependent backflow. log psi comes from CUDA kernels with cached rank-k determinant updates (`state/host_state.py:build`, framework `python`).

**Local official-verifier result, awaiting QMBL's rerun** (verifier 922cbd9, unmodified; default sampler; one H100 per run; 131072 samples, 64 chains each; state_hash `bc4a4961059d586a`):

| measurement | E_total | E/site |
|---|---|---|
| seed 1 | -215.7435 ± 0.0144 | -0.7491094 ± 0.0000499 |
| seed 3 | -215.7387 ± 0.0169 | -0.7490929 ± 0.0000586 |
| `combine` | -215.7415 ± 0.0109 | -0.7491025 ± 0.0000380 |

The seeds agree to 0.22 sigma. `combine` gives verified, claim_ready, new_record, below_estimates [] and problems []. Against the current best variational value on qmbl.org (VMC-stripes, -0.7483403 ± 0.0000313), the margin is 7.62e-4 per site (0.2195 total), 15.5 combined sigma. The FN-GFMC projected value (-0.7539792) is below this energy.

**Gate warnings.** On both runs, modes is `warn`: 1 of 64 chains (1.6%) sits about 1.1 above the median log|psi|, with weight 0.145 (seed 1) and 0.124 (seed 3). Tails pass (Hill index 3.07 and 3.30), and so does every other gate (R-hat 1.0054 and 1.0042, thermalisation, acceptance, repeat). `logpsi-check` passes on 96 configurations.

**Links.** Code, checkpoint (`state/run10_full.npz`, sha256 `fd6db5a242b28246b5b246df795159eb0c3c14dbce10f3e4e48668ce8d5d2885`), score cards, `combine` output and logs: https://github.com/alkaplan/qmbl-hubbard-6x48/tree/main/u8-nf126 (the entry's `code_url` pins the commit).
