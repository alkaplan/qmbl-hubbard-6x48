# 6x48 Hubbard, U=12, Nf=126 per spin (`Hubbard/rectangular-6x48_288_P_126_12`)

Generalised stripe BCS (BdG) Slater determinant with long-range density/spin Jastrow and per-site backflow,
optimised by stochastic reconfiguration from the published VarBench VMC-stripes state.

**Local official-verifier result, awaiting QMBL's rerun** (not yet accepted). Both measurements were run with the
pinned QMBL verifier (`op_verify.py score`, standard sampler, `--max-hours 4`, 131072 samples each) on one NVIDIA T4.

| | E total | E / site | wall time | gates |
|---|---|---|---|---|
| seed 1 | -180.4747 ± 0.0197 | -0.626648 ± 0.000068 | 3.42 h | qualified; modes warn |
| seed 2 | -180.4934 ± 0.0180 | -0.626713 ± 0.000063 | 3.30 h | qualified; modes and tails warn |
| **combined** | **-180.4849 ± 0.0133** | **-0.6266836 ± 0.0000462** | | seeds agree to 0.70 σ; verified, claim_ready |

Live best variational value (qmbl.org, VMC Jastrow+BF): -180.16 ± 0.01 (-0.6255556 ± 0.0000347 / site).
Margin: 0.325 total (0.00113 / site) below it, 19.5 σ with both errors combined. The energy lies above both
projected FN-GFMC rows (-182.065, -181.338), so `below_estimates` is empty and two standard-sampler seeds suffice.

- state_hash: `77f15b9f51d5da60`
- checkpoint: [`srb63.npz`](srb63.npz), sha256 `ced72219384ab44ae7ba68dfca41b28f74c39eb4c81bc633fafbdb2482f99a61`
- state code: [`host_state.py`](host_state.py) (`python:host_state.py:build`), sha256 `31ed0fd0d91563540d6a7572ebc81df1fe08d732b5cab9e40cf9b216927dfc59`
- verifier cards: [`scores/score_seed1.json`](scores/score_seed1.json), [`scores/score_seed2.json`](scores/score_seed2.json), combine: [`scores/combine.json`](scores/combine.json)

## Gate warnings
- **modes** (both seeds): a few chains sit higher in log|ψ| (seed 1: 6.2% of chains, Δ = +1.14, weight 0.61; seed 2: 4.7%, Δ = +1.33, weight 0.66). A probe of 128 chains found no translated stripes or other sectors: all chains share one stripe phase, and the high chains are not persistent (first/second-half medians uncorrelated).
- **tails** (seed 2): Hill index 2.99, just under the 3.0 warn line (seed 1: 3.21, pass).

## Reproduce
Requirements: the QMBL verifier environment (its `requirements.txt`), plus `cupy-cuda12x` for the CUDA kernels in
`gpu_kernels/hubkern`, and an NVIDIA GPU (a T4 takes ~3.4 h per 131072-sample measurement).

```bash
git clone https://github.com/quantum-many-body-leaderboard/verifier
VERIFIER=$PWD/verifier bash u12-nf126/run_score.sh 1      # logpsi-check, then a scored seed
```

`host_state.py` loads `srb63.npz` into `hubkern.StripeKernel` (fp64) and returns log ψ(x) for verifier configs.
`tools/cfg_srb63.npz` holds 16 configurations with log ψ from the pure-JAX reference
[`tools/mkcfg_site.py`](tools/mkcfg_site.py); `logpsi-check` agrees to 6e-14 ([`scores/logpsi_check_srb63.json`](scores/logpsi_check_srb63.json)).

Training code is in `src/` (`sr.py` defines the parametrisation: per-distance Jastrow, backflow, and the
66-parameter stripe BdG auxiliary Hamiltonian; `sr_ok.py` runs SR with O_k from the CUDA kernel), seeded from the
published state in `fortran/` (VarBench VMC-stripes `fort.10`, read by `src/fort10.py`). `tools/export_theta.py`
converts an SR checkpoint to the npz read by `host_state.py`. `diag/` has the seed-gap, mode and burn-in probes.

Compute: ~2 T4-hours of SR (plus short H100 tests) and 6.7 T4-hours for the two measurements.
Team: Alex Kaplan / Devin (Cognition AI). Licence: Apache-2.0 (see the repository's LICENSE).
