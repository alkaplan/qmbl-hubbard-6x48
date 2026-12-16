# logpsi-check of the Lanczos host state (gpu_kernels/lanczos/host_state.py from the lanczos branch); run in the work dir
set -xeo pipefail
export QMBL_HUBKERN=$PWD/gpu_kernels
nvidia-smi --query-gpu=name,memory.total --format=csv
(cd qmbl/stripes && PYTHONPATH=../../verifier python verify_ls_prep.py ../../state.npz ../../inst.json ../../out/cfg.npz 0)
python verifier/op_verify.py logpsi-check --instance-file inst.json --state python:gpu_kernels/lanczos/host_state.py:build --params state.npz --configs out/cfg.npz | tee out/logpsi_check.json
