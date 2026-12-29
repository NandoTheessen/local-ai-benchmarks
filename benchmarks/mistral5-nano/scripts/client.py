#!/usr/bin/env python3
"""
Engine-agnostic OpenAI-compatible HTTP client for Mistral 5 Nano benchmarks.

Supports:
  - strata   (strata-nemochonk / ncx serve)
  - ninfer   (ninfer-serve)
  - basalt   (basalt serve)
  - llama    (llama-server)
  - lamq     (lamq serve)
  - vllm     (vllm serve)
  - mlx      (botdevhq mlx-serve)

Design invariants:
  1. Official Mistral 5 Nano sampling defaults for quality evals:
     temperature=1.0, top_p=1.0, min_p=0.005, NO repetition penalty.
  2. Speed runs use temperature=0, seed=42 for repeatable trajectories and
     prepend a unique [RUN_NONCE: <uuid>] header on cold-prefill runs so
     always-on prefix caches cannot silently inflate prefill tok/s.
  3. Always records BOTH server-reported `timings` AND client-side streaming
     TTFT / prefill / decode speed as a universal fallback across engines.
"""
import json
import time
import urllib.error
import urllib.request
import uuid

MISTRAL5_OFFICIAL_SAMPLING = {
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
}


class EngineClient:
    def __init__(self, base_url="http://127.0.0.1:8080", engine="strata", model="default", api_key=None):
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
        """Query /v1/models so strict servers (NInfer, vLLM, Basalt, lamq) get their real model ID."""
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
        return self.model

    def wait_ready(self, timeout=1800, proc=None, log_path=None):
        """Wait for /health or /v1/models to answer (tiered loads can take minutes)."""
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
            for ep in ("/health", "/v1/models"):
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
        reasoning_effort="high",
        temperature=1.0,
        top_p=1.0,
        min_p=0.005,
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
            # Prepend to very first message so prefix cache misses from token 0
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
            body["min_p"] = float(min_p)
        if seed is not None:
            body["seed"] = int(seed)
        if stream:
            body["stream_options"] = {"include_usage": True}

        # Engine-specific reasoning_effort and cache handling
        if reasoning_effort:
            if self.engine == "llama":
                body["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
                body["reasoning_effort"] = reasoning_effort
            else:
                body["reasoning_effort"] = reasoning_effort

        if self.engine in ("llama", "strata"):
            body["cache_prompt"] = bool(cache_prompt)

        return body

    def chat(
        self,
        messages,
        *,
        max_tokens=4096,
        reasoning_effort="high",
        temperature=1.0,
        top_p=1.0,
        min_p=0.005,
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
            min_p=min_p,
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

        # Resolve token counts (prefer timings, fall back to OpenAI usage)
        prompt_n = timings.get("prompt_n") or usage.get("prompt_tokens")
        cache_n = timings.get("cache_n")
        pred_n = timings.get("predicted_n") or usage.get("completion_tokens")

        # Resolve prefill & decode speeds (native timings preferred, client-side fallback always recorded)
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
