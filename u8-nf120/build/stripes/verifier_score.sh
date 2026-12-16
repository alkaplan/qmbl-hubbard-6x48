# usage: [STATE=python:...:build] bash score.sh SEED [extra op_verify args]   (run in the work dir)
S=$1; shift
STATE=${STATE:-python:qmbl/stripes/host_sr.py:build}
export QMBL_HUBKERN=${QMBL_HUBKERN:-$PWD/gpu_kernels}
nvidia-smi --query-gpu=name,memory.total --format=csv
date -u
echo "+ QMBL_HUBKERN=$QMBL_HUBKERN python verifier/op_verify.py score --instance-file inst.json --state $STATE --params state.npz --seed $S --out out/score_seed$S.json $*"
python verifier/op_verify.py score --instance-file inst.json --state $STATE --params state.npz --seed $S --out out/score_seed$S.json "$@" 2>&1 | tee out/score_seed$S.log
rc=${PIPESTATUS[0]}; echo "rc=$rc"; date -u; exit $rc
