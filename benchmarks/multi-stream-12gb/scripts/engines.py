#!/usr/bin/env python3
"""
Unified server lifecycle, HF downloaders, and disk cleanup helpers for
12 GB VRAM + 32 GB System RAM Multi-Stream Benchmarks across:
  - Mistral 5 Nano (NInfer STQ 3b / STQ 2.5b / MXFP4; Basalt MXFP4)
  - Qwen 4 35B A3B (NInfer STQ 4.5b + IQ4_NL disk PLE; Strata Balanced/Compact v3; Basalt STQ 4.0b / NVFP4)
  - Muse Glimmer 1.5 30B (NInfer IQ3_XXS / IQ2_XS; Strata IQ3_XXS / IQ2_XS; Basalt STQ 3.00)
"""
import os
import pathlib
import shutil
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
        if pid in (me, ppid) or "run_pod_suite" in args or "watch_and_launch" in args:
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
        "strata-nemochonk",
        "strata-q4-lite",
        "strata-glimmer",
        "ninfer-serve",
        "basalt serve",
        "/bin/basalt",
        "ember_glimmer_serve",
        "glimmer_worker",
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
        raise RuntimeError("Port 8080 STILL occupied after stop_all_servers()!")
    time.sleep(1.0)


class VramBallast:
    """Optional CUDA ballast (NEVER used on real 12 GB cards; only when explicitly requested)."""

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
            print(f"  [VramBallast] Free {free_mib:.0f} MiB <= target {target_free_gib} GiB; skipped.", flush=True)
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
                raise RuntimeError(f"VramBallast exited: {line}")
        time.sleep(1.0)
        self.target_free_gib = target_free_gib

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
    local_dir = pathlib.Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir))
    sz = os.path.getsize(p)
    dt = max(time.time() - t0, 0.1)
    print(f"  HF {repo_id}/{filename}: {sz/1e9:.2f} GB in {dt:.1f}s ({sz/1e6/dt:.0f} MB/s)", flush=True)
    return pathlib.Path(p)


def reclaim_build_disk(work):
    """Remove CMake build intermediates + basalt_v011 + apt cache to free ~4-5 GB without breaking basalt_main runtime files."""
    work = pathlib.Path(work)
    bm_bin = work / "basalt_main/bin/basalt"
    if bm_bin.exists():
        shutil.rmtree(work / "basalt_main/build", ignore_errors=True)
        shutil.rmtree(work / "basalt_main/.git", ignore_errors=True)
        shutil.rmtree(work / "basalt_v011", ignore_errors=True)
        print("  [Disk cleanup] Removed basalt_main/build, .git, and basalt_v011", flush=True)
    sh("apt-get clean >/dev/null 2>&1 || true; rm -rf /var/lib/apt/lists/* /tmp/cuda-keyring.deb /root/.cache/pip 2>/dev/null || true")
    r = sh("df -h / | tail -n 1")
    print(f"  [Disk status] {r.stdout.strip()}", flush=True)


def purge_dir(path):
    """Free disk space after finishing a model family so peak disk stays <= 75 GB."""
    p = pathlib.Path(path)
    if p.exists():
        if p.is_file() or p.is_symlink():
            p.unlink(missing_ok=True)
        else:
            shutil.rmtree(p, ignore_errors=True)
        print(f"  [Disk cleanup] Removed {p}", flush=True)
    # Also prune HF hub cache blobs to reclaim space immediately
    hf_cache = pathlib.Path.home() / ".cache/huggingface/hub"
    if hf_cache.exists():
        shutil.rmtree(hf_cache, ignore_errors=True)


# ---------------------------------------------------------------------------
# Downloaders (Verified exact Dec 28, 2026 HuggingFace filenames)
# ---------------------------------------------------------------------------

def fetch_m5_ninfer(models_dir, variant="stq3"):
    sub = pathlib.Path(models_dir) / "mistral5" / variant
    mapping = {
        "stq3": ("WaveCut/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-3bit-NInfer-all",
                 "NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-3bit-ninferall-v4.ninfer"),
        "stq25": ("WaveCut/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-2.5bit-NInfer-all",
                  "NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-2.5bit-ninferall-v4.ninfer"),
        "mxfp4": ("WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all",
                  "NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer"),
    }
    repo, fn = mapping[variant]
    return hf_fetch(repo, fn, sub)


def fetch_m5_basalt(models_dir):
    return hf_fetch("jesdga/Mistral-5-Nano-Basalt", "Mistral-5-Nano-Preview-MXFP4.basalt", pathlib.Path(models_dir) / "mistral5" / "basalt")


def fetch_q4_ninfer(models_dir, variant="stq45"):
    sub = pathlib.Path(models_dir) / "qwen4" / "ninfer"
    mapping = {
        "stq45": ("WaveCut/Qwen4-35B-A3B-OrbitQuant-STQ-4.5bit-NInfer-all",
                  "Qwen4-35B-A3B-OrbitQuant-STQ-4.5bit-ninferall-v4.ninfer"),
        "stq3": ("WaveCut/Qwen4-35B-A3B-OrbitQuant-STQ-3bit-NInfer-all",
                 "Qwen4-35B-A3B-OrbitQuant-STQ-3bit-ninferall-v4.ninfer"),
        "iq4xs": ("WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-all",
                  "Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"),
    }
    repo, fn = mapping[variant]
    model_p = hf_fetch(repo, fn, sub)
    ngram_p = hf_fetch(
        "WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all",
        "Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer",
        sub,
    )
    return model_p, ngram_p


def fetch_q4_basalt(models_dir, variant="stq40"):
    sub = pathlib.Path(models_dir) / "qwen4" / "basalt"
    mapping = {
        "stq40": ("florian862-art/Qwen4-35B-A3B-STQ-Basalt", "Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt"),
        "stq275": ("florian862-art/Qwen4-35B-A3B-STQ-Basalt", "Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt"),
        "nvfp4": ("jesdga/Qwen4-35B-A3B-Basalt", "Qwen4-35B-A3B-NVFP4.basalt"),
    }
    repo, fn = mapping[variant]
    return hf_fetch(repo, fn, sub)


def fetch_glimmer_ninfer(models_dir, variant="iq3xxs"):
    sub = pathlib.Path(models_dir) / "glimmer15" / "ninfer"
    mapping = {
        "iq3xxs": ("WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-NInfer-all",
                   "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-ninferall-v4.ninfer"),
        "iq2xs": ("WaveCut/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-NInfer-all",
                  "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-ninferall-v4.ninfer"),
    }
    repo, fn = mapping[variant]
    return hf_fetch(repo, fn, sub)


def fetch_glimmer_basalt(models_dir):
    return hf_fetch(
        "florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt",
        "Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt",
        pathlib.Path(models_dir) / "glimmer15" / "basalt",
    )


def fetch_glimmer_strata_gguf(models_dir, quant="IQ3_XXS", with_dflash=False):
    sub = pathlib.Path(models_dir) / "glimmer15" / "gguf"
    repo = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
    p = hf_fetch(repo, f"Muse-Glimmer-1.5-30B-GSQ-RCO-{quant}.gguf", sub)
    paths = [p]
    if with_dflash:
        paths.append(hf_fetch(repo, "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf", sub))
    strata_dir = pathlib.Path.home() / ".local/share/strata/Strata-data/models/glimmer"
    strata_dir.mkdir(parents=True, exist_ok=True)
    for item in paths:
        dst = strata_dir / item.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(item, dst)
    return p


# ---------------------------------------------------------------------------
# Engine Starters (Explicit Multi-Stream Concurrency)
# ---------------------------------------------------------------------------

def start_ninfer(
    work,
    log_dir,
    cur,
    model_path,
    *,
    family,
    ctx=65536,
    max_concurrency=4,
    kv_dtype=None,
    kv_capacity=None,
    expert_residency=None,
    expert_host_mib=None,
    expert_locked_mib=None,
    expert_direct=None,
    host_cache_mib=None,
    ngram_table=None,
    ngram_residency="disk",
    embedding_residency=None,
    spec=None,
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
        "--max-concurrency", str(max_concurrency),
    ]
    if kv_dtype:
        cmd += ["--kv-dtype", kv_dtype]
    if kv_capacity is not None:
        cmd += ["--kv-capacity", str(kv_capacity)]
    if expert_residency:
        cmd += ["--expert-residency", expert_residency]
    if expert_host_mib is not None:
        cmd += ["--expert-host-mib", str(int(expert_host_mib))]
    if expert_locked_mib is not None:
        cmd += ["--expert-locked-mib", str(int(expert_locked_mib))]
    if expert_direct:
        cmd += ["--expert-direct", str(expert_direct)]
    if host_cache_mib is not None:
        cmd += ["--host-cache-mib", str(int(host_cache_mib))]
    if ngram_table:
        cmd += ["--ngram-table", str(ngram_table), "--ngram-residency", ngram_residency]
    if embedding_residency:
        cmd += ["--embedding-residency", embedding_residency]
    if spec is not None:
        cmd += ["--spec", str(spec)]

    print(f"  [NInfer] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    client = EngineClient(URL, engine="ninfer", family=family)
    client.wait_ready(timeout=600, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [NInfer] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def start_basalt(
    work,
    log_dir,
    cur,
    model_path,
    *,
    family,
    ctx=65536,
    max_running=4,
    kv="fp8",
    kv_resident=None,
    spec=None,
    resident_budget_gib=None,
    ple_io=None,
    vram_reserve_mib=350,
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
        "--gpu", "0",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--health-loading", "503",
        "--max-context", str(ctx),
        "--max-running", str(max_running),
        "--kv", kv,
        "--vram-reserve-mib", str(vram_reserve_mib),
    ]
    if spec is not None:
        cmd += ["--spec", str(spec)]
    if kv_resident is not None:
        cmd += ["--kv-resident", str(kv_resident)]
    if resident_budget_gib is not None:
        cmd += ["--resident-budget-gib", str(resident_budget_gib)]
    if ple_io is not None:
        cmd += ["--ple-io", str(ple_io)]

    print(f"  [Basalt] Starting ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    client = EngineClient(URL, engine="basalt", family=family)
    client.wait_ready(timeout=600, proc=cur["p"], log_path=log_path)
    cur["pid"] = cur["p"].pid
    dt = round(time.time() - t0, 1)
    print(f"  [Basalt] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt


def start_strata(
    work,
    log_dir,
    cur,
    *,
    family_cli,
    family,
    pack,
    ctx=32768,
    parallel=4,
    kv="int8",
    mtp="on",
    draft=None,
    ple=None,
    ram_budget_gib=None,
    vram_budget_gib=None,
    tag="strata",
):
    stop_all_servers(cur)
    log_path = pathlib.Path(log_dir) / f"server-{tag}.log"
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home()}/.local/bin:{pathlib.Path.home()}/.strata/bin:/usr/local/cuda/bin:" + env.get("PATH", "")
    env["STRATA_ENGINE_STALL_S"] = "0"

    ctx_str = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
    cmd = [
        "strata", "launch",
        "--family", family_cli,
        "--model", pack,
        "--context", ctx_str,
        "--parallel", str(parallel),
        "--vision", "off",
        "--port", "8080",
        "--no-api-key",
        "--restart", "--yes", "--no-tui",
    ]
    if kv:
        cmd += ["--kv", kv]
    if ple:
        cmd += ["--ple", ple]
    if ram_budget_gib is not None:
        cmd += ["--ram-budget-gib", str(int(ram_budget_gib))]
    if vram_budget_gib is not None:
        cmd += ["--vram-budget-gib", str(int(vram_budget_gib))]
    if draft is not None:
        cmd += ["--draft", draft, "--tune", "skip"]
    elif mtp is not None:
        cmd += ["--mtp", mtp]

    print(f"  [Strata] Launching ({tag}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(log_path, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=1800)

    if rc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-2000:]
        raise RuntimeError(f"Strata launch failed ({rc.returncode}):\n{tail}")
    txt = log_path.read_text(errors="replace")
    for bad in ("can't start it yet", "couldn't find an engine", "does not fit"):
        if bad in txt.lower():
            raise RuntimeError(f"Strata could not start ({bad}):\n{txt[-1200:]}")

    client = EngineClient(URL, engine="strata", family=family)
    client.wait_ready(timeout=480, log_path=log_path)
    r = sh("pgrep -f 'strata-(q4-lite|glimmer|nemochonk)' | head -n1")
    cur["pid"] = int(r.stdout.strip()) if r.stdout.strip().isdigit() else None
    dt = round(time.time() - t0, 1)
    print(f"  [Strata] Ready ({tag}, pid={cur['pid']}) in {dt}s", flush=True)
    return dt
