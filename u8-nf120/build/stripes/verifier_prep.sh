set -xeo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
cd qmbl/stripes && PYTHONPATH=../../verifier:../gpu_kernels python verify_prep.py ../../state.npz ../../inst.json ../../out/cfg.npz 0; cd ../..
python verifier/op_verify.py logpsi-check --instance-file inst.json --state python:qmbl/stripes/host_sr.py:build --params state.npz --configs out/cfg.npz | tee out/logpsi_check.json
python verifier/op_verify.py score --instance-file inst.json --state python:qmbl/stripes/host_sr.py:build --params state.npz --seed 11 --min-samples 8192 --max-hours 1 --out out/pilot.json
