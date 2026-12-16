#!/bin/bash
# Score the state with the QMBL verifier, as QMBL re-measures it.
# usage: VERIFIER=<verifier checkout> bash run_score.sh <seed> [--second]
# Needs the verifier's environment plus cupy (cupy-cuda12x, used by gpu_kernels/hubkern) and an NVIDIA GPU.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
V=${VERIFIER:?set VERIFIER to a checkout of quantum-many-body-leaderboard/verifier}
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$D/out"
cd "$V"
python op_verify.py logpsi-check --instance-file "$D/instance.json" --state "python:$D/host_state.py:build" \
  --params "$D/srb63.npz" --configs "$D/tools/cfg_srb63.npz" | tee "$D/out/logpsi_check.json"
python op_verify.py score --instance-file "$D/instance.json" --state "python:$D/host_state.py:build" \
  --params "$D/srb63.npz" --seed "$1" --max-hours 4 $2 --out "$D/out/score_s$1.json" \
  2>&1 | tee "$D/out/score_s$1.log"
