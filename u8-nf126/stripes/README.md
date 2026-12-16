# 6x48 U=8 Nf=132 record state (VarBench VMC-stripes) in JAX

`sjb.py` reimplements the Slater-Jastrow-backflow stripe state behind the QMBL record (-193.735 ± 0.009,
`Hubbard/rectangular-6x48_288_P_132_8`), in NetKet / qrec-verifier conventions.

- `x` = NetKet `SpinOrbitalFermions` config (576,), `x[:288]` = n_down, `x[288:]` = n_up, site `i = x*48 + y`.
- Particle-hole on spin down: matrix rows = backflowed up rows (asc site) then down-hole rows (asc site),
  288 orbitals `z` (576, 288); amplitude carries `(-1)^(sum of hole sites)`.
- Jastrow `0.5 q.W.q + 0.5 s.U.s` (diagonal included), `q = n_up - hole`, `s = n_up + hole - 1`.
- `logpsi(params, x)` from `make_logpsi(P)`; `params = init_params(P)` = {z, w, u, back}.
- `record_6x48_U8_N132.npz`: the published optimized parameters, dumped from the Fortran with `dump_fortran.py`.

Check: `PYTHONPATH=<qrec verifier> python check_eloc.py record_6x48_U8_N132.npz fortran_samples_400.txt.gz`
matches the Fortran local energies on all 400 samples under the verifier's Hubbard Hamiltonian: median 1e-14,
max 5e-9 per site (Fortran-side rounding drift between its scratch refreshes; the GPU kernel agrees with this port to 1e-12).
