#!/usr/bin/env bash
# Score the state as QMBL does, from the root of this repository:
#   VERIFIER=~/verifier bash u8-nf132/run.sh SEED [extra op_verify score args, e.g. --max-hours 4]
# VERIFIER is a checkout of quantum-many-body-leaderboard/verifier (922cbd9 was used), run in its environment
# plus jax[cuda12]==0.8.3 and cupy-cuda12x[ctk]==14.2.0 (the state's log psi runs in CuPy/CUDA).
set -eo pipefail
S=$1; shift
V=${VERIFIER:?set VERIFIER to a verifier checkout}
D=u8-nf132
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$D/out"
(cd $D/stripes && PYTHONPATH="$V" python verify_gen.py ../state.npz ../instance.json ../out/cfg.npz 0)
python "$V/op_verify.py" logpsi-check --instance-file $D/instance.json --state python:$D/stripes/host_gen.py:build \
  --params $D/state.npz --configs $D/out/cfg.npz
python "$V/op_verify.py" score --instance-file $D/instance.json --state python:$D/stripes/host_gen.py:build \
  --params $D/state.npz --seed "$S" --out "$D/out/score_seed$S.json" "$@"
