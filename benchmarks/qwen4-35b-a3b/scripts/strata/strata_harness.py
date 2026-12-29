#!/usr/bin/env python3
"""
Shared benchmark harness for Strata (v0.2.41+) and llama.cpp (dd3417bdc).
Fixes ALL methodology flaws caught in the Dec 24 forensic audit:
  - Identical prompts & caps across every GPU tier & engine
  - Warmup request before every fresh server
  - Streaming client TTFT + engine timings (prompt_per_second, predicted_per_second, draft_n/accepted, cache_n)
  - Explicit cache busting (cache_prompt=False + unique nonce prefix + cache_n logging)
  - Official Qwen4 thinking sampling (temp=1.0, top_p=0.95, top_k=20, presence_penalty=0.0) when think=True
  - Strict content-only AIME grading + full raw response & finish_reason logging
  - Real CUDA VRAM ballast option for transparently labeled VRAM-capped fallback tests
"""
import glob
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

URL = "http://127.0.0.1:8080"

# Exact canonical prompts matching Mac mini / RTX PRO 6000 / PRO 4500 / 3090 / 4090
STORY_PROMPT = (
    "Write a 500-word short story about a lighthouse keeper who finds a radio "
    "that only picks up tomorrow's weather."
)
BREAKOUT_PROMPT = (
    "Create a Breakout game in a single HTML file using canvas and plain JavaScript, "
    "with no external libraries. Include a paddle controlled by mouse and arrow keys, "
    "colorful bricks in rows, a score, 3 lives, particle effects when bricks break, "
    "and a speed increase each level. Add start and game-over screens with restart. "
    "Return only the code."
)
QUESTION_PROMPT = "Explain how a heat pump works to a 12-year-old in one paragraph."
NEEDLE_FACTS = [
    "The maintenance password for the Larkspur greenhouse is copper-violet-88.",
    "Captain Ondine Marsh keeps exactly 417 brass buttons in a blue tin.",
    "The Tuesday ferry to Port Wexley leaves at 6:42 in the morning.",
]


def sh(cmd, check=False):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}\n{r.stdout[-600:]}\n{r.stderr[-600:]}")
    return r


def detect_threads(max_threads=16):
    try:
        parts = pathlib.Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            quota = int(parts[0]) / int(parts[1])
            return max(4, min(max_threads, int(quota * 0.75)))
    except Exception:
        pass
    return min(max_threads, os.cpu_count() or 8)


def find_strata_server_pid():
    """Find the active Strata engine binary PID for RSS telemetry."""
    r = sh("pgrep -f 'strata-q4-lite|bin/strata|/strata ' | head -n 1")
    txt = r.stdout.strip()
    return int(txt) if txt.isdigit() else None


class VramBallast:
    """
    Holds a real PyTorch CUDA allocation so cudaMemGetInfo() / nvidia-smi sees
    only `target_free_gib` GiB free VRAM. Transparently labeled in all outputs.
    """
    def __init__(self):
        self.proc = None
        self.target_free_gib = None
        self.alloc_mib = 0

    def start(self, target_free_gib):
        self.stop()
        if target_free_gib is None:
            return
        # Query current free VRAM
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        free_mib, total_mib = [float(x.strip()) for x in out.split(",")]
        target_mib = int(target_free_gib * 1024)
        # Account for ~350 MiB PyTorch CUDA context overhead
        need_alloc_mib = int(free_mib - target_mib - 350)
        if need_alloc_mib <= 256:
            print(f"  [Ballast] GPU already has {free_mib:.0f} MiB free <= target {target_mib} MiB; no ballast needed.", flush=True)
            return
        code = (
            "import time, torch, sys\n"
            f"mib = {need_alloc_mib}\n"
            "t = torch.empty((mib, 1024, 256), dtype=torch.float32, device='cuda')\n"
            "torch.cuda.synchronize()\n"
            "print('BALLAST_READY', mib, flush=True)\n"
            "while True:\n"
            "    time.sleep(5)\n"
        )
        self.proc = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        t0 = time.time()
        while time.time() - t0 < 45:
            line = self.proc.stdout.readline()
            if "BALLAST_READY" in line:
                break
            if self.proc.poll() is not None:
                raise RuntimeError(f"Ballast exited early: {line}")
        time.sleep(1.0)
        out2 = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        self.target_free_gib = target_free_gib
        self.alloc_mib = need_alloc_mib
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
        self.alloc_mib = 0


def stop_all_servers(cur):
    """Stop any running llama-server or Strata server cleanly."""
    p = cur.get("p")
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    cur["p"] = None
    cur["pid"] = None
    # Stop strata launcher if running
    sh("strata launch --stop >/dev/null 2>&1 || true")
    sh("pkill -f 'serve/server.py' >/dev/null 2>&1 || true")
    sh("pkill -f 'llama-server' >/dev/null 2>&1 || true")
    # Wait until port 8080 is free
    t0 = time.time()
    while time.time() - t0 < 20:
        try:
            urllib.request.urlopen(URL + "/health", timeout=1)
            time.sleep(0.5)
        except Exception:
            break
    time.sleep(1.0)


def wait_server_health(timeout=420, proc=None, log_path=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            tail = pathlib.Path(log_path).read_text(errors="replace")[-2000:] if log_path and pathlib.Path(log_path).exists() else ""
            raise RuntimeError(f"Server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                body = r.read().decode(errors="replace")
                if r.status == 200 and ("ok" in body.lower() or "ready" in body.lower() or "status" in body.lower()):
                    # For Strata, verify status != loading if JSON
                    try:
                        j = json.loads(body)
                        st = str(j.get("status", "")).lower()
                        if st in ("loading", "starting", "unloaded"):
                            time.sleep(1.0)
                            continue
                    except Exception:
                        pass
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1.0)
    tail = pathlib.Path(log_path).read_text(errors="replace")[-2000:] if log_path and pathlib.Path(log_path).exists() else ""
    raise RuntimeError(f"Timed out waiting for server health after {timeout}s\n{tail}")


def prepare_strata_model_links(work: pathlib.Path, variant: str):
    """
    Create clean symlink layout for Strata so pre-downloaded HF files are picked up
    with zero redundant downloads:
      - compact_v3 -> official Compact (v3, 15.26 GB)
      - compact_v2 -> Compact v2 (11.49 GB) in isolated folder via --model-path
      - balanced_v3 -> official Balanced (v3, 24.87 GB)
      - ud_iq4_xs -> official UD-IQ4_XS (20.52 GB + 11.52 GB PLE)
    """
    src = work / "models/strata"
    usrc = work / "models/unsloth"
    # Strata stores models under ~/.local/share/strata/Strata-data/models/qwen4-35b-a3b
    default_models = pathlib.Path.home() / ".local/share/strata/Strata-data/models/qwen4-35b-a3b"
    default_models.mkdir(parents=True, exist_ok=True)

    def link(s: pathlib.Path, d: pathlib.Path):
        if d.is_symlink() or d.exists():
            if d.is_dir() and not d.is_symlink():
                return
            d.unlink()
        os.symlink(s, d)

    # Always link shared PLE, MTP, and tokenizer into default Strata qwen4 dir
    link(src / "Qwen4-35B-A3B-PLE-Q4.gguf", default_models / "Qwen4-35B-A3B-PLE-Q4.gguf")
    link(src / "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata", default_models / "Qwen4-35B-A3B-MTP.strata")
    if (src / "tokenizer").is_dir() and not (default_models / "tokenizer").exists():
        os.symlink(src / "tokenizer", default_models / "tokenizer")

    if variant == "compact_v3":
        # Remove any stale compact dense conversion if switching from v2
        link(src / "Qwen4-35B-A3B-Compact-v3.strata", default_models / "Qwen4-35B-A3B-Compact.strata")
        return ("official", "Compact", default_models / "Qwen4-35B-A3B-Compact.strata")

    elif variant == "compact_v2":
        v2_dir = work / "models/strata_v2_staged"
        v2_dir.mkdir(parents=True, exist_ok=True)
        link(src / "Qwen4-35B-A3B-Compact.strata", v2_dir / "Qwen4-35B-A3B-Compact.strata")
        link(src / "Qwen4-35B-A3B-PLE-Q4.gguf", v2_dir / "Qwen4-35B-A3B-PLE-Q4.gguf")
        link(src / "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata", v2_dir / "Qwen4-35B-A3B-MTP.strata")
        if (src / "tokenizer").is_dir() and not (v2_dir / "tokenizer").exists():
            os.symlink(src / "tokenizer", v2_dir / "tokenizer")
        return ("custom", "Compact-v2", v2_dir / "Qwen4-35B-A3B-Compact.strata")

    elif variant == "balanced_v3":
        link(src / "Qwen4-35B-A3B-Balanced-v3.strata", default_models / "Qwen4-35B-A3B-Balanced.strata")
        return ("official", "Balanced", default_models / "Qwen4-35B-A3B-Balanced.strata")

    elif variant == "ud_iq4_xs":
        s1 = usrc / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
        s2 = usrc / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
        link(s1, default_models / s1.name)
        link(s2, default_models / s2.name)
        return ("official", "UD-IQ4_XS", default_models / s1.name)

    else:
        raise ValueError(f"Unknown Strata variant: {variant}")


def start_strata_server(work: pathlib.Path, res_dir: pathlib.Path, cur: dict, variant: str, ctx: int, mtp: str = "on", kv: str = "int8", tag: str = "strata"):
    """
    Launch Strata headlessly via `strata launch --no-tui --yes` and verify it is serving on :8080.
    Falls back cleanly if custom-label v2 needs isolated data-dir swap.
    """
    stop_all_servers(cur)
    kind, model_arg, file_path = prepare_strata_model_links(work, variant)
    ctx_str = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)

    log_path = res_dir / f"strata-launch-{tag}.log"
    base_cmd = [
        "strata", "launch",
        "--context", ctx_str,
        "--kv", kv,
        "--vision", "off",
        "--parallel", "1",
        "--mtp", mtp,
        "--port", "8080",
        "--yes", "--no-tui",
    ]
    if kind == "official":
        cmd = base_cmd + ["--family", "qwen4-35b-a3b", "--model", model_arg]
        if model_arg in ("Compact", "Balanced", "Ultra"):
            cmd += ["--ple", "q4"]
    else:
        # Custom v2 file: pass --model-path and --custom-label
        cmd = base_cmd + ["--family", "qwen4-35b-a3b", "--model", "Compact", "--ple", "q4", "--model-path", str(file_path), "--custom-label", model_arg]

    print(f"  [Strata] Starting {variant} (ctx={ctx}, kv={kv}, mtp={mtp}): {' '.join(cmd)}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PATH"] = f"{pathlib.Path.home()}/.local/bin:/usr/local/cuda/bin:" + env.get("PATH", "")

    with open(log_path, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=900)

    launch_out = log_path.read_text(errors="replace")
    if rc.returncode != 0 and kind == "custom":
        # Fallback for Compact v2: swap Compact.strata symlink directly in default dir and clear derived files
        print(f"  [Strata] --model-path v2 returned {rc.returncode}, falling back to clean v2 swap...", flush=True)
        default_dir = pathlib.Path.home() / ".local/share/strata"
        fam_dir = default_dir / "Strata-data/models/qwen4-35b-a3b"
        # Clean derived compact dense/config files so setup prepares v2 fresh
        for pat in (
            "strata-qwen4-35b-a3b-compact*.json",
            "Strata-data/strata-qwen4-35b-a3b-compact*.json",
            "Strata-data/models/qwen4-35b-a3b/main/compact*",
            "Strata-data/models/qwen4-35b-a3b/*Compact*.done",
            "Strata-data/models/qwen4-35b-a3b/*compact*.done",
        ):
            for p in glob.glob(str(default_dir / pat)):
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
        c_link = fam_dir / "Qwen4-35B-A3B-Compact.strata"
        if c_link.is_symlink() or c_link.exists():
            c_link.unlink()
        os.symlink(work / "models/strata/Qwen4-35B-A3B-Compact.strata", c_link)
        cmd2 = base_cmd + ["--family", "qwen4-35b-a3b", "--model", "Compact", "--ple", "q4"]
        with open(log_path, "a") as lf:
            lf.write("\n=== FALLBACK V2 SWAP ===\n")
            rc = subprocess.run(cmd2, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=900)
        launch_out = log_path.read_text(errors="replace")

    if rc.returncode != 0:
        raise RuntimeError(f"strata launch failed ({rc.returncode}) for {variant}:\n{launch_out[-2000:]}")

    wait_server_health(timeout=300, log_path=log_path)
    boot_s = time.time() - t0
    cur["pid"] = find_strata_server_pid()

    # Record effective server status & config snapshot for full auditability
    status_info = {}
    for ep in ("/status", "/v1/status", "/health", "/config"):
        try:
            with urllib.request.urlopen(URL + ep, timeout=5) as r:
                status_info[ep] = json.loads(r.read())
        except Exception:
            pass
    (res_dir / f"strata-status-{tag}.json").write_text(json.dumps(status_info, indent=2))
    print(f"  [Strata] Ready ({tag}, pid={cur['pid']}) in {boot_s:.1f}s", flush=True)
    return boot_s, status_info


def start_llama_server(work: pathlib.Path, res_dir: pathlib.Path, cur: dict, model_path: str, threads: int, ctx: int, extra=(), tag="llama"):
    stop_all_servers(cur)
    t0 = time.time()
    log_path = res_dir / f"llama-server-{tag}.log"
    cmd = [
        str(work / "llama.cpp/build/bin/llama-server"),
        "-m", str(model_path),
        "-ngl", "99",
        "-t", str(threads),
        "--ctx-size", str(ctx),
        "--parallel", "1",
        "--cache-ram", "0",
        "--metrics", "--offline",
        "--host", "127.0.0.1", "--port", "8080",
        *extra,
    ]
    print(f"  [llama.cpp] Starting {tag}: {' '.join(cmd)}", flush=True)
    lf = open(log_path, "w")
    cur["p"] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    wait_server_health(timeout=300, proc=cur["p"], log_path=log_path)
    boot_s = time.time() - t0
    print(f"  [llama.cpp] Ready ({tag}, ctx={ctx}) in {boot_s:.1f}s", flush=True)
    return boot_s


def http_post_json(path, body, timeout=1800):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def tokenize_text(text: str) -> list[int]:
    d = json.load(http_post_json("/tokenize", {"content": text}, timeout=120))
    return d["tokens"]


def detokenize_tokens(tokens: list[int]) -> str:
    d = json.load(http_post_json("/detokenize", {"tokens": tokens}, timeout=120))
    return d["content"]


def chat_stream(
    messages,
    *,
    max_tokens: int = 1024,
    think: bool = False,
    effort: str = "high",
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    seed: int = 42,
    cache_bust: bool = True,
    timeout: int = 1800,
):
    """
    Unified streaming OpenAI /v1/chat/completions client for BOTH Strata and llama-server.
    Measures true client-side streaming TTFT + captures engine timings (prompt_per_second,
    predicted_per_second, cache_n, draft_n, draft_n_accepted) + full content & reasoning.
    """
    if isinstance(messages, str):
        msgs = [{"role": "user", "content": messages}]
    else:
        msgs = [dict(m) for m in messages]

    if cache_bust:
        nonce = f"[bench-run:{uuid.uuid4().hex[:8]}]\n"
        # Prepend nonce to first system or user message so server prefix cache cannot match prior calls
        msgs[0] = {**msgs[0], "content": nonce + str(msgs[0]["content"])}

    body = {
        "model": "qwen4",
        "messages": msgs,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "cache_prompt": not cache_bust,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if think:
        body["reasoning_effort"] = effort
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if presence_penalty is not None:
        body["presence_penalty"] = presence_penalty

    t0 = time.perf_counter()
    first = None
    content_parts = []
    reason_parts = []
    timings = {}
    usage = {}
    finish = None

    with http_post_json("/v1/chat/completions", body, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except ValueError:
                continue
            if d.get("error"):
                raise RuntimeError(f"Server error: {d['error']}")
            if d.get("timings"):
                timings = d["timings"]
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                dl = ch.get("delta") or {}
                c = dl.get("content") or ""
                rc = dl.get("reasoning_content") or ""
                if c or rc:
                    if first is None:
                        first = time.perf_counter() - t0
                    if c:
                        content_parts.append(c)
                    if rc:
                        reason_parts.append(rc)

    wall_s = time.perf_counter() - t0
    content = "".join(content_parts)
    reasoning = "".join(reason_parts)

    prompt_n = timings.get("prompt_n")
    cache_n = timings.get("cache_n")
    if cache_n is None:
        cache_n = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    if prompt_n is None and usage.get("prompt_tokens") is not None:
        prompt_n = usage["prompt_tokens"] - (cache_n or 0)

    written = timings.get("predicted_n") or usage.get("completion_tokens") or 0
    read_tps = timings.get("prompt_per_second")
    if read_tps is None and prompt_n and timings.get("prompt_ms"):
        read_tps = prompt_n / (timings["prompt_ms"] / 1000.0)
    write_tps = timings.get("predicted_per_second")
    if write_tps is None and written and timings.get("predicted_ms"):
        write_tps = written / (timings["predicted_ms"] / 1000.0)
    if write_tps is None and first is not None and written > 1 and wall_s > first:
        write_tps = (written - 1) / (wall_s - first)

    draft_n = timings.get("draft_n") or 0
    draft_acc = timings.get("draft_n_accepted") or 0
    accept_pct = round(100.0 * draft_acc / draft_n, 1) if draft_n else None

    return {
        "content": content,
        "reasoning": reasoning,
        "finish": finish,
        "ttft_s": round(first, 3) if first is not None else None,
        "wall_s": round(wall_s, 3),
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "read_tps": round(float(read_tps), 1) if read_tps else 0.0,
        "written": written,
        "write_tps": round(float(write_tps), 1) if write_tps else 0.0,
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 1),
        "predicted_ms": round(float(timings.get("predicted_ms") or 0.0), 1),
        "draft_n": draft_n,
        "draft_acc": draft_acc,
        "accept_pct": accept_pct,
    }


def warmup_server():
    r = chat_stream("Say OK.", max_tokens=8, think=False, temperature=0.0, cache_bust=True)
    print(f"  Warmup OK: {r['written']} tok in {r['wall_s']}s ({r['write_tps']} tok/s, accept={r['accept_pct']}%)", flush=True)
    return r
