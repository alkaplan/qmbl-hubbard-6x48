# 6x48 U=8 stripe Slater-Jastrow-backflow state (VarBench VMC-stripes) in JAX

`sjb.py` reimplements the Slater-Jastrow-backflow stripe state behind the VarBench VMC-stripes records on the 6x48
U=8 rows, in NetKet / qrec-verifier conventions.

- `x` = NetKet `SpinOrbitalFermions` config (576,), `x[:288]` = n_down, `x[288:]` = n_up, site `i = x*48 + y`.
- Particle-hole on spin down: matrix rows = backflowed up rows (asc site) then down-hole rows (asc site),
  288 orbitals `z` (576, 288); amplitude carries `(-1)^(sum of hole sites)`.
- Jastrow `0.5 q.W.q + 0.5 s.U.s` (diagonal included), `q = n_up - hole`, `s = n_up + hole - 1`.
- `logpsi(params, x)` from `make_logpsi(P)`; `params = init_params(P)` = {z, w, u, back}.

## Nf=120 (`Hubbard/rectangular-6x48_288_P_120_8`, record -236.376 ± 0.009) and the fast local energy

- `record_6x48_U8_N120.npz`: published parameters of the Nf=120 VMC-stripes script, same format (dumped with
  `dump_fortran.py`; identical to a direct dump of the Fortran arrays). `fortran_samples_400_N120.txt.gz`: 400 Fortran samples.
- `fastel.py`: `make_fast(P, bonds, U)` -> local energy from one `M^-1` per configuration and 16x16 determinants per hop
  (low-rank ratios), and `logpsi_lanczos` = log psi + log(1 + alpha E_loc), the one-Lanczos-step state as a
  verifier-compatible log psi.
- `PYTHONPATH=<qrec verifier> python check_fast.py record_6x48_U8_N120.npz fortran_samples_400_N120.txt.gz 120`:
  fast vs generic (NetKet operator) local energies agree to 1e-10 in total energy, and both match the Fortran.

## Scoring an SR state with the official qrec verifier (host state)

- `export_sr_state.py record.npz sr_params.npz state.npz [U]`: SR parameters {z, Jw, Ju, back} -> one npz with the
  sjb keys (numpy copy of `sr.make_ext(P)[1]`, checked bit-identical against it when JAX is installed).
- `host_sr.py`: `--state python:host_sr.py:build --params state.npz`, log psi by `hubkern` `CachedLogpsi`
  (alkaplan/qmbl-hubbard main `gpu_kernels/`, found at `$QMBL_HUBKERN` or `../gpu_kernels`).
- `verify_prep.py`: log psi vs `sjb.make_logpsi` (JAX), cache determinism, `StripeKernel.eloc` vs the verifier's
  generic local energy; writes the `cfg.npz` for `op_verify.py logpsi-check`.
