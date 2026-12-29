#!/usr/bin/env python3
"""
Unified server lifecycle & model download helpers for Mistral 5 Nano engines:
  - Strata      (strata launch / strata-nemochonk ncx)
  - NInfer-all  (ninfer-serve --expert-residency device|host|disk)
  - Basalt      (basalt serve, Blackwell sm_120 & Basalt-RTX40 Ada sm_89)
  - llama.cpp   (llama-server with Unsloth UD-Q4_K_XL / UD-IQ2_XXS + optional MTP)
  - LookAtMyQuant (lamq serve for 24GB / 32GB Row-Trellis packs)

Also provides VramBallast (real PyTorch CUDA allocation for transparently labeled
VRAM-capped home-lab tests when physical 8/12 GB cards aren't stocked).
"""
import glob
import json
import os
import pathlib
import site
import subprocess
import sys
import time
import urllib.request

from client import EngineClient

URL = "http://127.0.0.1:8080"


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def detect_threads(max_threads=16):
    try:
        parts = pathlib.Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            quota = int(parts[0]) / int(parts[1])
            return max(4, min(max_threads, int(quota * 0.75)))
    except Exception:
        pass
    return min(max_threads, os.cpu_count() or 8)


def cuda13_ld_path():
    """Return LD_LIBRARY_PATH additions for pip-installed nvidia-cublas-cu13 / cudart-cu13."""
    paths = []
    for base in set(site.getsitepackages() + [site.getusersitepackages()]):
        for sub in ("nvidia/cublas/lib", "nvidia/cuda_runtime/lib", "nvidia/cu13/lib"):
            d = pathlib.Path(base) / sub
            if d.is_dir():
                paths.append(str(d))
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    return ":".join(paths + ([existing] if existing else []))


import socket


def _port_open(port=8080):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _kill_matching_procs(patterns, sig):
    me = os.getpid()
    ppid = os.getppid()
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        args = parts[1]
        if pid in (me, ppid) or "run_tier_pod" in args or "run_accuracy_pod" in args or "resume_32gb" in args:
            continue
        if any(pat in args for pat in patterns):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass


def stop_all_servers(cur):
    import signal

    p = cur.get("p")
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    cur["p"] = None
    cur["pid"] = None
    env_path = f"{pathlib.Path.home()}/.local/bin:{pathlib.Path.home()}/.strata/bin:/usr/local/bin:/usr/bin:/bin"
    sh(f"PATH={env_path} strata launch --stop >/dev/null 2>&1 || true")
    patterns = (
        "strata_control.runtime",
        "serve.server",
        "strata-nemochonk",
        "ninfer-serve",
        "basalt serve",
        "llama-server",
        "lamq serve",
    )
    _kill_matching_procs(patterns, signal.SIGTERM)
    time.sleep(1.5)
    _kill_matching_procs(patterns, signal.SIGKILL)
    sh("fuser -k 8080/tcp >/dev/null 2>&1 || true")
    t0 = time.time()
    while time.time() - t0 < 20:
        if not _port_open(8080):
            break
        sh("fuser -k -9 8080/tcp >/dev/null 2>&1 || true")
        time.sleep(0.5)
    if _port_open(8080):
        raise RuntimeError("Port 8080 is STILL occupied after stop_all_servers()!")
    time.sleep(1.0)


class VramBallast:
    """Holds a real CUDA allocation so nvidia-smi / cudaMemGetInfo sees target_free_gib free."""
    def __init__(self):
        self.proc = None
        self.target_free_gib = None

    def start(self, target_free_gib):
        self.stop()
        if target_free_gib is None:
            return
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        free_mib, _ = [float(x.strip()) for x in out.split(",")]
        need_alloc_mib = int(free_mib - int(target_free_gib * 1024) - 350)
        if need_alloc_mib <= 256:
            print(f"  [Ballast] Free VRAM {free_mib:.0f} MiB <= target {target_free_gib} GiB; no ballast needed.", flush=True)
            return
        code = (
            "import time, torch\n"
            f"mib = {need_alloc_mib}\n"
            "t = torch.empty((mib, 1024, 256), dtype=torch.float32, device='cuda')\n"
            "torch.cuda.synchronize()\n"
            "print('BALLAST_READY', mib, flush=True)\n"
            "while True: time.sleep(5)\n"
        )
        self.proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        while time.time() - t0 < 45:
            line = self.proc.stdout.readline()
            if "BALLAST_READY" in line:
                break
            if self.proc.poll() is not None:
                raise RuntimeError(f"Ballast exited: {line}")
        time.sleep(1.0)
        self.target_free_gib = target_free_gib
        out2 = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        print(f"  [Ballast] Active for {target_free_gib} GiB cap (used/free/total MiB = {out2})", flush=True)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None
        self.target_free_gib = None


def hf_fetch(repo_id, filename, local_dir):
    from huggingface_hub import hf_hub_download

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    t0 = time.time()
    p = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir))
    sz = os.path.getsize(p)
    dt = max(time.time() - t0, 0.1)
    print(f"  HF {repo_id}/{filename}: {sz/1e9:.2f} GB in {dt:.1f}s ({sz/1e6/dt:.0f} MB/s)", flush=True)
    return pathlib.Path(p)


def ensure_strata_packs(models_dir, packs=("Compact", "Ultra"), with_dmtp5=True):
    sdir = pathlib.Path(models_dir) / "strata"
    sdir.mkdir(parents=True, exist_ok=True)
    repo = "strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata"
    files = [
        "tokenizer/tekken.json",
        "tokenizer/tokenizer.json",
        "tokenizer/chat_template.jinja",
        "tokenizer/generation_config.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/config.json",
        "tokenizer/params.json",
    ]
    for pk in packs:
        files.append(f"NemoChonk-Nano-95B-A7B-{pk}.strata")
    if with_dmtp5:
        files.append("NemoChonk-Nano-95B-A7B-DMTP5.strata")
    out = {}
    for fn in files:
        out[fn] = hf_fetch(repo, fn, sdir)
    # Symlink into Strata's default model directory so `strata launch` finds them immediately
    strata_default = pathlib.Path.home() / ".local/share/strata/Strata-data/models/nemochonk"
    strata_default.mkdir(parents=True, exist_ok=True)
    for item in sdir.iterdir():
        dst = strata_default / item.name
        if dst.is_symlink() or dst.exists():
            if dst.is_dir() and not dst.is_symlink():
                continue
            dst.unlink()
        os.symlink(item, dst)
    return sdir


def ensure_ninfer_pack(models_dir):
    ndir = pathlib.Path(models_dir) / "ninfer"
    ndir.mkdir(parents=True, exist_ok=True)
    return hf_fetch(
        "WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all",
        "NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer",
        ndir,
    )


def ensure_basalt_pack(models_dir):
    bdir = pathlib.Path(models_dir) / "basalt"
    bdir.mkdir(parents=True, exist_ok=True)
    return hf_fetch(
        "jesdga/Mistral-5-Nano-Basalt",
        "Mistral-5-Nano-Preview-MXFP4.basalt",
        bdir,
    )


def ensure_unsloth_gguf(models_dir, quant="UD-Q4_K_XL", with_mtp=True):
    udir = pathlib.Path(models_dir) / "unsloth"
    udir.mkdir(parents=True, exist_ok=True)
    repo = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
    if quant == "UD-Q4_K_XL":
        p1 = hf_fetch(repo, "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", udir)
        hf_fetch(repo, "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf", udir)
        model_p = p1
    elif quant == "UD-Q2_K_XL":
        model_p = hf_fetch(repo, "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf", udir)
    elif quant == "UD-IQ2_XXS":
        model_p = hf_fetch(repo, "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", udir)
    else:
        raise ValueError(f"Unsupported Unsloth quant: {quant}")
    mtp_p = hf_fetch(repo, "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", udir) if with_mtp else None
    return model_p, mtp_p


def find_strata_nemochonk_bin():
    for base in (pathlib.Path.home() / ".local/share/strata", pathlib.Path.home() / ".strata", pathlib.Path("/root/.local")):
        for hit in sorted(base.rglob("strata-nemochonk")):
            if hit.is_file() and os.access(hit, os.X_OK):
                return hit
    return None


def start_strata(work, log_dir, cur, pack="Compact", ctx=131072, mtp="off", ram_gib=None, vram_gib=None, tag="strata"):
    """
    Launch Strata for NemoChonk. Uses `strata launch --no-tui --yes` on first boot
    (which downloads/installs the `strata-nemochonk` CUDA binary automatically if needed),
    and supports explicit `--ram-gib` / `--vram-gib` home-lab caps via strata-nemochonk directly
    or via strata launch flags.
    """
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home()}/.local/bin:{pathlib.Path.home()}/.strata/bin:/usr/local/cuda/bin:" + env.get("PATH", "")

    # Use `strata launch` to ensure component `strata-nemochonk` is installed and wired
    ctx_str = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
    cmd = [
        "strata", "launch",
        "--family", "nemochonk",
        "--model", pack,
        "--context", ctx_str,
        "--vision", "off",
        "--mtp", mtp,
        "--port", "8080",
        "--restart", "--yes", "--no-tui",
    ]
    if ram_gib is not None:
        cmd += ["--ram-budget-gib", str(ram_gib)]
    if vram_gib is not None:
        cmd += ["--vram-budget-gib", str(vram_gib)]

    print(f"  [Strata] Launching ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(log_path, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=1800)

    if rc.returncode != 0 and (ram_gib is not None or vram_gib is not None):
        # Fallback: launch once without custom caps to guarantee binary install, then invoke strata-nemochonk directly if needed
        txt = log_path.read_text(errors="replace")
        if "unrecognized arguments" in txt or "unknown" in txt.lower():
            print(f"  [Strata] CLI rejected cap flags; checking direct strata-nemochonk binary...", flush=True)
            ncx = find_strata_nemochonk_bin()
            if ncx is None:
                # Install component via normal strata launch then stop
                base_cmd = [
                    "strata", "launch", "--family", "nemochonk", "--model", pack,
                    "--context", "32k", "--vision", "off", "--mtp", "off",
                    "--port", "8080", "--yes", "--no-tui",
                ]
                with open(log_path, "a") as lf:
                    subprocess.run(base_cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=1800)
                stop_all_servers(cur)
                ncx = find_strata_nemochonk_bin()
            if ncx is not None:
                sdir = pathlib.Path(work) / "models/strata"
                dcmd = [
                    str(ncx), "serve",
                    "--model", str(sdir / f"NemoChonk-Nano-95B-A7B-{pack}.strata"),
                    "--ctx", str(ctx),
                    "--host", "127.0.0.1", "--port", "8080",
                ]
                if mtp == "on":
                    dcmd += ["--dmtp5", str(sdir / "NemoChonk-Nano-95B-A7B-DMTP5.strata")]
                if ram_gib is not None:
                    dcmd += ["--ram-gib", str(ram_gib)]
                if vram_gib is not None:
                    dcmd += ["--vram-gib", str(vram_gib)]
                print(f"  [Strata ncx direct] {' '.join(dcmd)}", flush=True)
                lf = open(log_path, "a")
                cur["p"] = subprocess.Popen(dcmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
                client = EngineClient(URL, engine="strata")
                client.wait_ready(timeout=1800, proc=cur["p"], log_path=log_path)
                cur["pid"] = cur["p"].pid
                return round(time.time() - t0, 1)

    if rc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-2000:]
        raise RuntimeError(f"Strata launch failed ({rc.returncode}):\n{tail}")

    launch_txt = log_path.read_text(errors="replace")
    for bad in ("can't start it yet", "couldn't find an engine", "does not fit"):
        if bad in launch_txt.lower():
            raise RuntimeError(f"Strata could not start ({bad}):\n{launch_txt[-1200:]}")

    client = EngineClient(URL, engine="strata")
    client.wait_ready(timeout=480, log_path=log_path)
    r = sh("pgrep -f 'strata-nemochonk' | head -n1")
    cur["pid"] = int(r.stdout.strip()) if r.stdout.strip().isdigit() else None
    dt = round(time.time() - t0, 1)
    print(f"  [Strata] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def start_ninfer(work, log_dir, cur, model_path, ctx=131072, residency="host", host_mib=None, mtp="off", tag="ninfer"):
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    bin_p = pathlib.Path(work) / "bin/ninfer-serve"
    cmd = [
        str(bin_p),
        str(model_path),
        "--host", "127.0.0.1",
        "--port", "8080",
        "--max-context", str(ctx),
        "--expert-residency", residency,
    ]
    if host_mib is not None:
        cmd += ["--expert-host-mib", str(int(host_mib))]
    if mtp == "off":
        cmd += ["--spec", "none"]
    else:
        cmd += ["--spec", "mtp", "--draft-tokens", "2"]

    print(f"  [NInfer] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    client = EngineClient(URL, engine="ninfer")
    client.wait_ready(timeout=900, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [NInfer] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def start_basalt(work, log_dir, cur, model_path, ctx=131072, spec=8, kv="fp8", ram_gib=None, tag="basalt"):
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    bin_p = pathlib.Path(work) / "bin/basalt"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = cuda13_ld_path()
    cmd = [
        str(bin_p), "serve",
        str(model_path),
        "--host", "127.0.0.1",
        "--port", "8080",
        "--health-loading", "503",
        "--max-context", str(ctx),
        "--kv", kv,
        "--spec", str(spec),
    ]
    if ram_gib is not None:
        cmd += ["--resident-budget-gib", str(ram_gib)]
    print(f"  [Basalt] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    client = EngineClient(URL, engine="basalt")
    client.wait_ready(timeout=900, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [Basalt] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def start_llama(work, log_dir, cur, model_path, ctx=131072, threads=None, kv="q8_0", ncmoe=None, mtp_path=None, tag="llama"):
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    bin_p = pathlib.Path(work) / "bin/llama-server"
    t = threads or detect_threads(16)
    cmd = [
        str(bin_p),
        "-m", str(model_path),
        "-t", str(t),
        "--ctx-size", str(ctx),
        "-fa", "on",
        "-ctk", kv, "-ctv", kv,
        "--parallel", "1",
        "--cache-ram", "0",
        "--host", "127.0.0.1",
        "--port", "8080",
    ]
    if ncmoe is not None:
        cmd += ["-ngl", "99", "-ncmoe", str(int(ncmoe))]
    else:
        # Do NOT pass -ngl 99 with -fit on (llama.cpp aborts auto-fit if -ngl is user-set!)
        cmd += ["-fit", "on"]
    if mtp_path:
        cmd += ["-md", str(mtp_path), "--spec-draft-n-max", "3"]

    print(f"  [llama.cpp] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    client = EngineClient(URL, engine="llama")
    client.wait_ready(timeout=900, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [llama.cpp] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def start_lamq(log_dir, cur, repo_id, preset="all", drafter=False, ctx=None, tag="lamq"):
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    cmd = [
        "lamq", "serve",
        repo_id,
        "--device", "cuda",
        "--preset", preset,
        "--host", "127.0.0.1",
        "--port", "8080",
    ]
    if ctx is not None:
        cmd += ["--context", str(ctx)]
    if drafter:
        cmd += ["--mtp"]
    else:
        cmd += ["--no-mtp"]
    print(f"  [lamq] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    client = EngineClient(URL, engine="lamq")
    client.wait_ready(timeout=1800, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [lamq] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt
