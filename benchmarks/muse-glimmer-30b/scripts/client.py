#!/usr/bin/env python3
"""
Engine-agnostic OpenAI-compatible HTTP client for Muse Glimmer 1.5 30B benchmarks.

Supports:
  - basalt       (basalt serve — Dense STQ + --kv-resident auto)
  - ninfer       (ninfer-serve — GSQ-RCO + DFlash-2)
  - strata       (Niko1221/Strata strata-glimmer — GSQ-RCO + hybrid CPU/GPU FFN)
  - strata_sm86  (alesha-pro/Strata glimmer_serve.py — Ampere sm_86 custom engine)
  - llama        (llama-server — GGUF + draft-dflash baseline & 8 GB -ngl fallback)

Muse Glimmer 1.5 invariants:
  1. Official sampling for quality evals: temperature=1.0, top_p=0.95, top_k=64,
     zero repetition penalty.
  2. Pins `current_date="2026-12-26"` in `chat_template_kwargs` so Meta's date-bearing
     system template never busts prefix caches across UTC midnight.
  3. Normalizes Muse Glimmer channel framing (`to=self` reasoning vs `to=user` content)
     even if an engine leaks raw `<|start|>assistant to=...<|message|>` markers.
  4. Speed runs use temperature=0, seed=42 + unique `[RUN_NONCE]` header on cold prefill.
"""
import json
import re
import time
import urllib.error
import urllib.request
import uuid

GLIMMER_OFFICIAL_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
}
PINNED_DATE = "2026-12-26"

_CHANNEL_RE = re.compile(
    r"<\|start\|>assistant\s+to=([^\s<]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|start\|>|$)",
    re.S,
)


def split_raw_glimmer_channels(content, reasoning):
    """Fallback splitter if a server emits raw Muse channel tags inside content."""
    if not content or "<|start|>assistant" not in content:
        return content, reasoning
    user_parts = []
    self_parts = [reasoning] if reasoning else []
    for recipient, body in _CHANNEL_RE.findall(content):
        if recipient == "self":
            self_parts.append(body)
        elif recipient in ("user", "commentary"):
            user_parts.append(body)
    if user_parts or self_parts:
        return "".join(user_parts).strip(), "".join(self_parts).strip()
    return content, reasoning


class EngineClient:
    def __init__(self, base_url="http://127.0.0.1:8080", engine="ninfer", model="default", api_key=None):
        self.base_url = base_url.rstrip("/")
        self.engine = engine.lower()
        self.model = model
        self.api_key = api_key

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def resolve_model_id(self):
        if self.model and self.model != "default":
            return self.model
        try:
            req = urllib.request.Request(self.base_url + "/v1/models", headers=self._headers())
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200:
                    d = json.loads(r.read().decode("utf-8", errors="replace"))
                    items = d.get("data") or []
                    if items and items[0].get("id"):
                        self.model = items[0]["id"]
        except Exception:
            pass
        if self.model == "default" and self.engine == "strata_sm86":
            self.model = "muse-glimmer"
        return self.model

    def wait_ready(self, timeout=1800, proc=None, log_path=None):
        t0 = time.time()
        if proc is not None:
            time.sleep(1.5)
        while time.time() - t0 < timeout:
            if proc is not None and proc.poll() is not None:
                tail = ""
                if log_path:
                    try:
                        tail = open(log_path, errors="replace").read()[-2000:]
                    except Exception:
                        pass
                raise RuntimeError(f"Server exited rc={proc.returncode}:\n{tail}")
            endpoints = ("/health",) if self.engine == "basalt" else ("/health", "/v1/models")
            for ep in endpoints:
                try:
                    req = urllib.request.Request(self.base_url + ep, headers=self._headers())
                    with urllib.request.urlopen(req, timeout=3) as r:
                        if r.status == 200:
                            if proc is not None and proc.poll() is not None:
                                continue
                            body = r.read().decode("utf-8", errors="replace")
                            try:
                                j = json.loads(body)
                                st = str(j.get("status", "")).lower()
                                if st in ("loading", "starting", "unloaded"):
                                    break
                            except Exception:
                                pass
                            self.resolve_model_id()
                            return round(time.time() - t0, 2)
                except Exception:
                    pass
            time.sleep(0.5)
        raise TimeoutError(f"Server at {self.base_url} not ready after {timeout}s")

    def build_body(
        self,
        messages,
        *,
        max_tokens=4096,
        reasoning_effort="low",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        seed=42,
        stream=True,
        cold_nonce=False,
        cache_prompt=False,
    ):
        if isinstance(messages, str):
            msgs = [{"role": "user", "content": messages}]
        else:
            msgs = [dict(m) for m in messages]

        if cold_nonce and msgs:
            nonce = f"[RUN_NONCE:{uuid.uuid4().hex[:12]}]\n"
            msgs[0]["content"] = nonce + str(msgs[0].get("content", ""))

        if self.model == "default":
            self.resolve_model_id()

        body = {
            "model": self.model,
            "messages": msgs,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": bool(stream),
        }
        if temperature > 0:
            body["top_p"] = float(top_p)
            if top_k is not None:
                body["top_k"] = int(top_k)
        if seed is not None:
            body["seed"] = int(seed)
        if stream and self.engine != "strata_sm86":
            body["stream_options"] = {"include_usage": True}

        ct_kwargs = {"current_date": PINNED_DATE}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
            ct_kwargs["reasoning_effort"] = reasoning_effort
        if self.engine in ("basalt", "ninfer", "llama", "strata"):
            body["chat_template_kwargs"] = ct_kwargs
        if self.engine in ("llama", "strata"):
            body["cache_prompt"] = bool(cache_prompt)

        return body

    def chat(
        self,
        messages,
        *,
        max_tokens=4096,
        reasoning_effort="low",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        seed=42,
        stream=True,
        cold_nonce=False,
        cache_prompt=False,
        timeout=3600,
    ):
        body = self.build_body(
            messages,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stream=stream,
            cold_nonce=cold_nonce,
            cache_prompt=cache_prompt,
        )
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        t0 = time.perf_counter()
        first_tok_t = None
        content_parts = []
        reasoning_parts = []
        finish_reason = None
        timings = {}
        usage = {}
        stream_chunks = 0

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if not stream:
                    d = json.loads(resp.read().decode("utf-8", errors="replace"))
                    t_end = time.perf_counter()
                    ch = (d.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    finish_reason = ch.get("finish_reason")
                    timings = d.get("timings") or {}
                    usage = d.get("usage") or {}
                    wall_s = t_end - t0
                    ttft_s = None
                else:
                    for raw in resp:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if not payload or payload == "[DONE]":
                            continue
                        d = json.loads(payload)
                        if "error" in d:
                            raise RuntimeError(f"Server stream error: {d['error']}")
                        if d.get("timings"):
                            timings = d["timings"]
                        if d.get("usage"):
                            usage = d["usage"]
                        for ch in d.get("choices") or []:
                            dl = ch.get("delta") or {}
                            if ch.get("finish_reason"):
                                finish_reason = ch["finish_reason"]
                            rc = dl.get("reasoning_content") or dl.get("reasoning") or ""
                            cc = dl.get("content") or ""
                            if rc or cc:
                                if first_tok_t is None:
                                    first_tok_t = time.perf_counter()
                                stream_chunks += 1
                            if rc:
                                reasoning_parts.append(rc)
                            if cc:
                                content_parts.append(cc)
                    t_end = time.perf_counter()
                    content = "".join(content_parts)
                    reasoning = "".join(reasoning_parts)
                    wall_s = t_end - t0
                    ttft_s = (first_tok_t - t0) if first_tok_t is not None else wall_s
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {e.code} from {self.base_url}: {err_txt}") from e

        content, reasoning = split_raw_glimmer_channels(content, reasoning)

        prompt_n = timings.get("prompt_n") or usage.get("prompt_tokens")
        cache_n = timings.get("cache_n")
        pred_n = timings.get("predicted_n") or usage.get("completion_tokens")

        srv_read_tps = timings.get("prompt_per_second")
        srv_write_tps = timings.get("predicted_per_second")

        cli_read_tps = None
        cli_write_tps = None
        if ttft_s and ttft_s > 0 and prompt_n:
            cli_read_tps = round(prompt_n / ttft_s, 1)
        if first_tok_t is not None and pred_n and pred_n > 1:
            gen_s = max(wall_s - ttft_s, 1e-6)
            cli_write_tps = round((pred_n - 1) / gen_s, 1)

        draft_n = timings.get("draft_n")
        draft_acc = timings.get("draft_n_accepted")
        accept_rate = round(draft_acc / draft_n, 3) if draft_n else None

        return {
            "content": content,
            "reasoning": reasoning,
            "finish": finish_reason,
            "wall_s": round(wall_s, 3),
            "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
            "prompt_n": prompt_n,
            "cache_n": cache_n,
            "written_n": pred_n,
            "read_tps": round(srv_read_tps, 1) if srv_read_tps else cli_read_tps,
            "write_tps": round(srv_write_tps, 1) if srv_write_tps else cli_write_tps,
            "srv_read_tps": round(srv_read_tps, 1) if srv_read_tps else None,
            "srv_write_tps": round(srv_write_tps, 1) if srv_write_tps else None,
            "cli_read_tps": cli_read_tps,
            "cli_write_tps": cli_write_tps,
            "accept_rate": accept_rate,
            "draft_n": draft_n,
            "draft_accepted": draft_acc,
            "stream_chunks": stream_chunks,
        }
