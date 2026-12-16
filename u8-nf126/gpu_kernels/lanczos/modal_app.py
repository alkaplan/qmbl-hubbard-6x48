"""Run the 6x48 Lanczos-step scorer (score_ls.py) or the Lanczos benchmark on a Modal H100.

  modal run lanczos/modal_app.py --npz ../stripes/record_6x48_U8_N132.npz --args "--U 8 --alpha auto --walkers 512 --nmeas 64"
  modal run lanczos/modal_app.py --bench-only
  modal run lanczos/modal_app.py::run_dir --src mydir --cmd "python op_verify.py score ..."
Local npz / sample files are shipped with the call; results land in the `qmbl-lanczos` volume and ./modal_out/.
run_dir ships a local directory to an H100 container (64 GB RAM, CuPy + JAX/NetKet), runs `cmd` in it and copies
back everything the command writes under out/ to ./modal_out/<tag>/.
Auth: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in the environment.
"""
import json, os, pathlib, shlex, subprocess, time
import modal

GK = pathlib.Path(__file__).resolve().parents[1]
REMOTE = "/root/gpu_kernels"
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("numpy==2.2.6", "cupy-cuda12x==14.2.0", "nvidia-cuda-nvrtc-cu12==12.9.86", "scipy", "pytest")
    .add_local_dir(GK, REMOTE, ignore=["**/__pycache__", "modal_out"])
)
verify_image = (
    # pins of the QMBL verifier's requirements (Python 3.13, jax 0.8.3, netket 3.22.4) plus CuPy for hubkern
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.13")
    .pip_install("jax[cuda12]==0.8.3", "jaxlib==0.8.3", "netket==3.22.4", "flatbuffers==25.12.19", "cupy-cuda12x==14.2.0",
                 "nvidia-cuda-nvrtc-cu12==12.9.86", "nvidia-cublas-cu12", "scipy")
    .env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
)
app = modal.App("qmbl-lanczos", image=image)
vol = modal.Volume.from_name("qmbl-lanczos", create_if_missing=True)


@app.function(gpu="H100", timeout=4 * 3600, volumes={"/out": vol})
def score(files: dict, args: list, tag: str) -> dict:
    os.makedirs("/tmp/in", exist_ok=True)
    for name, data in files.items():
        pathlib.Path("/tmp/in", name).write_bytes(data)
    out = f"/out/{tag}"
    cmd = ["python", f"{REMOTE}/lanczos/score_ls.py", *args, "--out", out]
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    subprocess.run(cmd, check=True, cwd="/tmp/in")
    vol.commit()
    return {"summary": json.load(open(out + ".json")), "npz": open(out + ".npz", "rb").read()}


@app.function(gpu="H100", timeout=4 * 3600, volumes={"/out": vol})
def local_op(files: dict, args: list, tag: str) -> dict:
    os.makedirs("/tmp/in", exist_ok=True)
    for name, data in files.items():
        pathlib.Path("/tmp/in", name).write_bytes(data)
    out = f"/out/{tag}"
    subprocess.run(["python", f"{REMOTE}/lanczos/local_op.py", *args, "--out", out], check=True, cwd="/tmp/in")
    vol.commit()
    return {k: open(out + k, "rb").read() for k in (".json", ".npz", "_coef.npz", "_pilot.npz")
            if os.path.exists(out + k)}


@app.local_entrypoint()
def run_local_op(npz: str, args: str = "", samples: str = "", coef: str = "", tag: str = ""):
    """modal run lanczos/modal_app.py::run_local_op --npz ../stripes/record_6x48_U8_N132.npz --args "--period 8" """
    files = {pathlib.Path(npz).name: pathlib.Path(npz).read_bytes()}
    extra = ["--npz", pathlib.Path(npz).name]
    if samples:
        files[pathlib.Path(samples).name] = pathlib.Path(samples).read_bytes()
        extra += ["--samples", pathlib.Path(samples).name]
    if coef:
        files["coef_" + pathlib.Path(coef).name] = pathlib.Path(coef).read_bytes()
        extra += ["--coef", "coef_" + pathlib.Path(coef).name]
    tag = tag or f"lo_{pathlib.Path(npz).stem}_{int(time.time())}"
    r = local_op.remote(files, extra + shlex.split(args), tag)
    os.makedirs("modal_out", exist_ok=True)
    for k, v in r.items():
        pathlib.Path("modal_out", tag + k).write_bytes(v)
    print(r[".json"].decode())


@app.function(gpu="H100", timeout=1800)
def bench(files: dict, script: str, extra: list) -> str:
    os.makedirs("/tmp/in", exist_ok=True)
    for name, data in files.items():
        pathlib.Path("/tmp/in", name).write_bytes(data)
    r = subprocess.run(["python", f"{REMOTE}/{script}", "/tmp/in", *extra], capture_output=True, text=True)
    return r.stdout + r.stderr[-3000:]


@app.function(image=verify_image, gpu="H100", memory=65536, cpu=8, timeout=12 * 3600, volumes={"/out": vol})
def run_remote_dir(tar: bytes, cmd: str, tag: str) -> dict:
    import io, tarfile
    work = "/root/work"
    tarfile.open(fileobj=io.BytesIO(tar)).extractall(work)
    os.makedirs(f"{work}/out", exist_ok=True)
    t = time.time()
    import shutil
    part = pathlib.Path(f"/out/{tag}")
    part.mkdir(parents=True, exist_ok=True)
    so, se = pathlib.Path("/root/run_stdout.txt"), pathlib.Path("/root/run_stderr.txt")   # outside out/: cmd may recreate it
    p = subprocess.Popen(cmd, shell=True, cwd=work, stdout=open(so, "w"), stderr=open(se, "w"), text=True)
    while p.poll() is None:                  # partial logs / energies survive a lost container
        time.sleep(60)
        outd = pathlib.Path(f"{work}/out")
        for f in [so, se] + (list(outd.iterdir()) if outd.is_dir() else []):
            if f.is_file() and f.stat().st_size < 50_000_000:
                shutil.copy2(f, part / f.name)
        vol.commit()
    os.makedirs(f"{work}/out", exist_ok=True)
    shutil.copy2(so, f"{work}/out/{so.name}"); shutil.copy2(se, f"{work}/out/{se.name}")
    r = subprocess.CompletedProcess(cmd, p.returncode, so.read_text(), se.read_text())
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(f"{work}/out", arcname=tag)
    pathlib.Path(f"/out/{tag}.tar.gz").write_bytes(buf.getvalue()); vol.commit()
    return {"rc": r.returncode, "stdout": r.stdout[-200000:], "stderr": r.stderr[-50000:], "out": buf.getvalue(),
            "seconds": time.time() - t}


@app.local_entrypoint()
def run_dir(src: str, cmd: str, tag: str = ""):
    import io, tarfile
    tag = tag or f"{pathlib.Path(src).resolve().name}_{int(time.time())}"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(src, arcname=".", filter=lambda ti: None if "__pycache__" in ti.name or "/.git" in ti.name else ti)
    r = run_remote_dir.remote(buf.getvalue(), cmd, tag)
    os.makedirs("modal_out", exist_ok=True)
    tarfile.open(fileobj=io.BytesIO(r["out"])).extractall("modal_out", filter="data")
    pathlib.Path("modal_out", tag + ".log").write_text(r["stdout"] + "\n--- stderr ---\n" + r["stderr"])
    print(r["stdout"][-5000:]); print(r["stderr"][-3000:])
    print(f"rc={r['rc']}  {r['seconds']:.0f}s  outputs in modal_out/{tag}/")


@app.local_entrypoint()
def main(npz: str = "", samples: str = "", args: str = "", tag: str = "", bench_only: bool = False):
    stripes = GK.parent / "stripes"
    if bench_only:
        files = {n: (stripes / n).read_bytes() for n in ("record_6x48_U8_N132.npz", "fortran_samples_400.txt.gz")}
        print(bench.remote(files, "bench/bench_lanczos.py", ["64", "256", "1024"]))
        return
    files = {os.path.basename(npz): pathlib.Path(npz).read_bytes()}
    a = shlex.split(args) + ["--npz", os.path.basename(npz)]
    if samples:
        files[os.path.basename(samples)] = pathlib.Path(samples).read_bytes()
        a += ["--samples", os.path.basename(samples)]
    tag = tag or f"{pathlib.Path(npz).stem}_{int(time.time())}"
    r = score.remote(files, a, tag)
    os.makedirs("modal_out", exist_ok=True)
    pathlib.Path("modal_out", tag + ".npz").write_bytes(r["npz"])
    pathlib.Path("modal_out", tag + ".json").write_text(json.dumps(r["summary"], indent=1))
    print(json.dumps(r["summary"]))
