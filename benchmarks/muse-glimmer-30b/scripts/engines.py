#!/usr/bin/env python3
"""
Unified server lifecycle & model download helpers for Muse Glimmer 1.5 30B engines:
  - Basalt      (jesdga95/basalt main or v0.11.0 — Dense STQ PAIR1 + --kv-resident auto)
  - NInfer-all  (ninfer-serve — native GSQ-RCO IQ3_XXS / IQ2_XS + DFlash-2)
  - Strata      (Niko1221/Strata strata-glimmer — GSQ-RCO + auto hybrid CPU/GPU FFN <11.5 GB)
  - Strata sm86 (alesha-pro/Strata glimmer_serve.py — Ampere sm_86 native GGUF + DFlash-2)
  - llama.cpp   (llama-server — GGUF + draft-dflash 1-row baseline & 8 GB -ngl fallback)

Also provides VramBallast for VRAM-capped sweeps when a specific VRAM tier isn't stocked.
"""
import os
import pathlib
import signal
import site
import socket
import subprocess
import sys
import time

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
    paths = ["/usr/local/cuda-13.0/lib64", "/usr/local/cuda/lib64"]
    for base in set(site.getsitepackages() + [site.getusersitepackages()]):
        for sub in ("nvidia/cublas/lib", "nvidia/cuda_runtime/lib", "nvidia/cu13/lib"):
            d = pathlib.Path(base) / sub
            if d.is_dir():
                paths.append(str(d))
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    return ":".join([p for p in paths if pathlib.Path(p).is_dir()] + ([existing] if existing else []))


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
        if pid in (me, ppid) or "run_tier_pod" in args or "watch_and_launch" in args:
            continue
        if any(pat in args for pat in patterns):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass


def stop_all_servers(cur):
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
        "strata-glimmer",
        "glimmer_serve.py",
        "glimmer_runner",
        "ninfer-serve",
        "basalt serve",
        "basalt --serve",
        "/bin/basalt",
        "llama-server",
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
        self.proc = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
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


# ---------------------------------------------------------------------------
# Model Downloaders (Strict Clean-Room BF16 Packs Only — Zero Meta QAT Junk)
# ---------------------------------------------------------------------------

def ensure_gsq_rco_gguf(models_dir, quants=("IQ3_XXS", "IQ2_XS"), with_dflash=True):
    """Download ISTA-DASLab GSQ-RCO GGUFs + DFlash-2 Q4_K drafter and symlink for Strata."""
    gdir = pathlib.Path(models_dir) / "gsq_rco"
    gdir.mkdir(parents=True, exist_ok=True)
    repo = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
    paths = {}
    for q in quants:
        fn = f"Muse-Glimmer-1.5-30B-GSQ-RCO-{q}.gguf"
        paths[q] = hf_fetch(repo, fn, gdir)
    if with_dflash:
        paths["dflash"] = hf_fetch(repo, "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf", gdir)

    # Also symlink into Strata's default glimmer model directory so `strata launch` reuses instantly
    strata_dir = pathlib.Path.home() / ".local/share/strata/Strata-data/models/glimmer"
    strata_dir.mkdir(parents=True, exist_ok=True)
    for p in paths.values():
        dst = strata_dir / p.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(p, dst)
    return paths


def ensure_ninfer_gsq(models_dir, quant="IQ3_XXS"):
    ndir = pathlib.Path(models_dir) / "ninfer"
    ndir.mkdir(parents=True, exist_ok=True)
    repo = f"WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-{quant}-NInfer-all"
    fn = f"Muse-Glimmer-1.5-30B-GSQ-RCO-{quant}-ninferall-v4.ninfer"
    return hf_fetch(repo, fn, ndir)


def ensure_basalt_stq(models_dir, variant="3.00bpw-Attn3.50"):
    bdir = pathlib.Path(models_dir) / "basalt"
    bdir.mkdir(parents=True, exist_ok=True)
    repo = "florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt"
    fn = f"Muse-Glimmer-1.5-30B-STQ-{variant}.basalt"
    return hf_fetch(repo, fn, bdir)


def ensure_alesha_tokenizer_dir(models_dir):
    """Fetch only the 3 tiny tokenizer/template files (~28 MB) required by alesha-pro/Strata."""
    root = pathlib.Path(models_dir) / "alesha_meta"
    packed = root / "packed-int4"
    packed.mkdir(parents=True, exist_ok=True)
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"):
        hf_fetch("meta-models/Muse-Glimmer-1.5-30B", fn, packed)
    return root


# ---------------------------------------------------------------------------
# Engine Starters
# ---------------------------------------------------------------------------

def basalt_kv_resident_mode(work):
    """Returns 'auto' if basalt main is installed (museglimmer supports 0, host, auto), else None."""
    if (pathlib.Path(work) / "basalt_main/bin/basalt").exists():
        return "auto"
    bin_p = pathlib.Path(work) / "bin/basalt"
    if not bin_p.exists():
        return None
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = cuda13_ld_path()
    r = subprocess.run([str(bin_p), "--help"], capture_output=True, text=True, env=env)
    txt = r.stdout + r.stderr
    if "--kv-resident" in txt and ("museglimmer" in txt or "auto" in txt.split("--kv-resident", 1)[1][:400]):
        return "auto"
    return None


def start_basalt(
    work,
    log_dir,
    cur,
    model_path,
    *,
    ctx=131072,
    spec=16,
    kv="int8",
    kv_resident=None,
    vram_reserve_mib=300,
    tag="basalt",
):
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    bin_p = pathlib.Path(work) / "bin/basalt"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = cuda13_ld_path()
    cmd = [
        str(bin_p), "serve",
        str(model_path),
        "--python", sys.executable,
        "--gpu", "0",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--health-loading", "503",
        "--max-context", str(ctx),
        "--kv", kv,
        "--spec", str(spec),
        "--vram-reserve-mib", str(vram_reserve_mib),
    ]
    if kv_resident:
        mode = basalt_kv_resident_mode(work)
        if mode == "auto":
            cmd += ["--kv-resident", str(kv_resident)]
    print(f"  [Basalt] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    client = EngineClient(URL, engine="basalt")
    client.wait_ready(timeout=600, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [Basalt] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def start_ninfer(
    work,
    log_dir,
    cur,
    model_path,
    *,
    ctx=131072,
    kv_dtype="int8",
    spec="dflash2",
    draft_tokens=None,
    embedding_residency="host",
    tag="ninfer",
):
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    bin_p = pathlib.Path(work) / "bin/ninfer-serve"
    cmd = [
        str(bin_p),
        str(model_path),
        "--host", "127.0.0.1",
        "--port", "8080",
        "--no-webui",
        "--max-context", str(ctx),
        "--max-concurrency", "1",
        "--kv-dtype", kv_dtype,
        "--embedding-residency", embedding_residency,
    ]
    if spec == "none" or not spec:
        cmd += ["--spec", "none"]
    else:
        cmd += ["--spec", "dflash2"]
        if draft_tokens is not None:
            cmd += ["--draft-tokens", str(draft_tokens)]
    print(f"  [NInfer] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    client = EngineClient(URL, engine="ninfer")
    client.wait_ready(timeout=600, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [NInfer] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def find_strata_glimmer_bin():
    for base in (pathlib.Path.home() / ".local/share/strata", pathlib.Path.home() / ".strata", pathlib.Path("/root/.local")):
        for hit in sorted(base.rglob("strata-glimmer")):
            if hit.is_file() and os.access(hit, os.X_OK):
                return hit
    return None


def start_strata(
    work,
    log_dir,
    cur,
    *,
    pack="GSQ-RCO-IQ3_XXS",
    ctx=131072,
    dflash="on",
    kv="q8_0",
    tag="strata",
):
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home()}/.local/bin:{pathlib.Path.home()}/.strata/bin:/usr/local/cuda/bin:" + env.get("PATH", "")
    env["STRATA_ENGINE_STALL_S"] = "0"

    ctx_str = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
    strata_data_dir = str(pathlib.Path.home() / ".local/share/strata/Strata-data")
    cmd = [
        "strata", "launch",
        "--family", "glimmer",
        "--model", pack,
        "--data-dir", strata_data_dir,
        "--context", ctx_str,
        "--vision", "off",
        "--draft", dflash,
        "--tune", "skip",
        "--no-api-key",
        "--port", "8080",
        "--restart", "--yes", "--no-tui",
    ]
    if kv and kv != "auto":
        cmd += ["--kv", kv]

    print(f"  [Strata] Launching ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(log_path, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=1800)

    if rc.returncode != 0:
        # Retry without --kv if CLI doesn't accept it
        txt = log_path.read_text(errors="replace")
        if "--kv" in cmd and ("unrecognized" in txt.lower() or "unknown" in txt.lower()):
            cmd2 = [c for i, c in enumerate(cmd) if c != "--kv" and (i == 0 or cmd[i - 1] != "--kv")]
            print(f"  [Strata] Retrying without --kv: {' '.join(cmd2)}", flush=True)
            with open(log_path, "a") as lf:
                rc = subprocess.run(cmd2, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=1800)

    if rc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-2000:]
        raise RuntimeError(f"Strata launch failed ({rc.returncode}):\n{tail}")

    launch_txt = log_path.read_text(errors="replace")
    for bad in ("can't start it yet", "couldn't find an engine", "does not fit"):
        if bad in launch_txt.lower():
            raise RuntimeError(f"Strata could not start ({bad}):\n{launch_txt[-1200:]}")

    client = EngineClient(URL, engine="strata")
    client.wait_ready(timeout=480, log_path=log_path)
    r = sh("pgrep -f 'strata-glimmer' | head -n1")
    cur["pid"] = int(r.stdout.strip()) if r.stdout.strip().isdigit() else None
    dt = round(time.time() - t0, 1)
    print(f"  [Strata] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def start_strata_sm86(
    work,
    log_dir,
    cur,
    *,
    model_dir,
    gguf_path,
    draft_gguf=None,
    ctx=131072,
    kv_type="int8",
    vram_budget=None,
    tag="strata_sm86",
):
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    base = pathlib.Path(work) / "strata_sm86/engine/src/glimmer15"
    runner = base / "build/glimmer_runner"
    serve_py = base / "glimmer_serve.py"
    if not runner.exists():
        raise RuntimeError(f"alesha-pro glimmer_runner not built at {runner}")

    cmd = [
        sys.executable, str(serve_py), "serve",
        "--model-dir", str(model_dir),
        "--runner", str(runner),
        "--gguf", str(gguf_path),
        "--max-ctx", str(ctx),
        "--kv-type", kv_type,
        "--host", "127.0.0.1",
        "--port", "8080",
    ]
    if draft_gguf:
        cmd += ["--draft-gguf", str(draft_gguf)]
    else:
        cmd += ["--no-draft"]
    if vram_budget:
        cmd += ["--vram-budget", str(vram_budget)]

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = cuda13_ld_path()
    print(f"  [Strata sm86] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    client = EngineClient(URL, engine="strata_sm86")
    client.wait_ready(timeout=600, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [Strata sm86] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def start_llama(
    work,
    log_dir,
    cur,
    model_path,
    *,
    ctx=65536,
    kv="q8_0",
    draft_path=None,
    ngl=None,
    threads=None,
    tag="llama",
):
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
        "--host", "127.0.0.1",
        "--port", "8080",
    ]
    if ngl is not None:
        cmd += ["-ngl", str(int(ngl))]
    else:
        cmd += ["-fit", "on"]
    if draft_path:
        cmd += [
            "--model-draft", str(draft_path),
            "--spec-type", "draft-dflash",
            "--spec-draft-n-max", "15",
            "-ngld", "999",
        ]

    print(f"  [llama.cpp] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    client = EngineClient(URL, engine="llama")
    client.wait_ready(timeout=600, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [llama.cpp] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt
