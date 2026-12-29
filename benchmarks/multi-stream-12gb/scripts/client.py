#!/usr/bin/env python3
"""
Multi-model, multi-engine OpenAI streaming HTTP client with concurrent batch execution.
Supports:
  - Engines: ninfer, basalt, strata
  - Families: mistral5, qwen4, glimmer15
"""
import concurrent.futures
import json
import re
import statistics
import time
import urllib.error
import urllib.request
import uuid

PINNED_DATE = "2026-12-28"
_CHANNEL_RE = re.compile(
    r"<\|start\|>assistant\s+to=([^\s<]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|start\|>|$)",
    re.S,
)


def _split_glimmer(content, reasoning):
    if not content or "<|start|>assistant" not in content:
        return content, reasoning
    user_parts, self_parts = [], ([reasoning] if reasoning else [])
    for rec, body in _CHANNEL_RE.findall(content):
        if rec == "self":
            self_parts.append(body)
        elif rec in ("user", "commentary"):
            user_parts.append(body)
    if user_parts or self_parts:
        return "".join(user_parts).strip(), "".join(self_parts).strip()
    return content, reasoning


class EngineClient:
    def __init__(self, base_url="http://127.0.0.1:8080", engine="ninfer", family="mistral5", model="default"):
        self.base_url = base_url.rstrip("/")
        self.engine = engine.lower()
        self.family = family.lower()
        self.model = model

    def _headers(self):
        return {"Content-Type": "application/json"}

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
        return self.model

    def wait_ready(self, timeout=1200, proc=None, log_path=None):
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
                                if str(j.get("status", "")).lower() in ("loading", "starting", "unloaded"):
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
        max_tokens=512,
        reasoning_effort="low",
        temperature=0.0,
        seed=42,
        stream=True,
        cold_nonce=False,
        cache_prompt=False,
    ):
        msgs = [{"role": "user", "content": messages}] if isinstance(messages, str) else [dict(m) for m in messages]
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
        if seed is not None:
            body["seed"] = int(seed)
        if stream:
            body["stream_options"] = {"include_usage": True}

        ct_kwargs = {}
        if self.family == "glimmer15":
            ct_kwargs["current_date"] = PINNED_DATE
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
            ct_kwargs["reasoning_effort"] = reasoning_effort
        if ct_kwargs:
            body["chat_template_kwargs"] = ct_kwargs
        if self.engine in ("strata",):
            body["cache_prompt"] = bool(cache_prompt)
        return body

    def chat(
        self,
        messages,
        *,
        max_tokens=512,
        reasoning_effort="low",
        temperature=0.0,
        seed=42,
        cold_nonce=False,
        cache_prompt=False,
        timeout=1800,
    ):
        body = self.build_body(
            messages,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            seed=seed,
            stream=True,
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
        content_parts, reasoning_parts = [], []
        finish_reason = None
        timings, usage = {}, {}
        stream_chunks = 0

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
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
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {e.code} from {self.base_url}: {err_txt}") from e

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        if self.family == "glimmer15":
            content, reasoning = _split_glimmer(content, reasoning)

        wall_s = t_end - t0
        ttft_s = (first_tok_t - t0) if first_tok_t is not None else wall_s
        prompt_n = timings.get("prompt_n") or usage.get("prompt_tokens")
        cache_n = timings.get("cache_n")
        pred_n = timings.get("predicted_n") or usage.get("completion_tokens") or stream_chunks

        cli_read_tps = round(prompt_n / ttft_s, 1) if (ttft_s > 0 and prompt_n) else None
        cli_write_tps = None
        if first_tok_t is not None and pred_n and pred_n > 1:
            gen_s = max(wall_s - ttft_s, 1e-6)
            cli_write_tps = round((pred_n - 1) / gen_s, 1)

        srv_read = timings.get("prompt_per_second")
        srv_write = timings.get("predicted_per_second")

        return {
            "content": content,
            "reasoning": reasoning,
            "finish": finish_reason,
            "t_start": t0,
            "t_first_tok": first_tok_t or t_end,
            "t_end": t_end,
            "wall_s": round(wall_s, 3),
            "ttft_s": round(ttft_s, 3),
            "gen_s": round(max(wall_s - ttft_s, 0.0), 3),
            "prompt_n": prompt_n,
            "cache_n": cache_n,
            "written_n": pred_n,
            "read_tps": round(srv_read, 1) if srv_read else cli_read_tps,
            "write_tps": round(srv_write, 1) if srv_write else cli_write_tps,
            "cli_write_tps": cli_write_tps,
            "stream_chunks": stream_chunks,
        }

    def run_concurrent(self, requests_list, *, stagger_s=0.0):
        """
        Dispatch N requests concurrently (optional stagger_s between launches) and compute
        true wall-clock aggregate decode & prefill metrics alongside per-stream distributions.
        Each item in requests_list is a dict of kwargs for self.chat().
        """
        n = len(requests_list)
        results = [None] * n
        errors = [None] * n

        def worker(idx, kw):
            if stagger_s > 0 and idx > 0:
                time.sleep(stagger_s * idx)
            return self.chat(**kw)

        t_batch_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = {ex.submit(worker, i, kw): i for i, kw in enumerate(requests_list)}
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                try:
                    results[i] = fut.result()
                except Exception as e:
                    errors[i] = str(e)
        t_batch_end = time.perf_counter()

        ok = [r for r in results if r is not None]
        if not ok:
            return {
                "concurrency": n,
                "succeeded": 0,
                "failed": n,
                "errors": [e for e in errors if e],
            }

        tot_prompt = sum((r.get("prompt_n") or 0) for r in ok)
        tot_written = sum((r.get("written_n") or 0) for r in ok)
        batch_wall_s = max(t_batch_end - t_batch_start, 1e-6)

        # True overlap-aware decode window: from earliest first-token to latest end-of-stream
        decode_window_s = max(max(r["t_end"] for r in ok) - min(r["t_first_tok"] for r in ok), 1e-6)
        agg_decode_tps = round(tot_written / decode_window_s, 1)

        # Sum of per-stream client decode rates (steady-state concurrency indicator)
        per_stream_writes = [r["cli_write_tps"] for r in ok if r.get("cli_write_tps")]
        ttfts = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]

        # True aggregate prefill window: from earliest start to latest first-token
        prefill_window_s = max(max(r["t_first_tok"] for r in ok) - min(r["t_start"] for r in ok), 1e-6)
        agg_prefill_tps = round(tot_prompt / prefill_window_s, 1) if tot_prompt else None

        return {
            "concurrency": n,
            "succeeded": len(ok),
            "failed": n - len(ok),
            "errors": [e for e in errors if e],
            "batch_wall_s": round(batch_wall_s, 2),
            "decode_window_s": round(decode_window_s, 2),
            "tot_prompt_tok": tot_prompt,
            "tot_written_tok": tot_written,
            "agg_prefill_tps": agg_prefill_tps,
            "agg_decode_tps": agg_decode_tps,
            "sum_stream_decode_tps": round(sum(per_stream_writes), 1) if per_stream_writes else None,
            "per_stream_decode_med": round(statistics.median(per_stream_writes), 1) if per_stream_writes else None,
            "per_stream_decode_min": round(min(per_stream_writes), 1) if per_stream_writes else None,
            "per_stream_decode_max": round(max(per_stream_writes), 1) if per_stream_writes else None,
            "ttft_min_s": round(min(ttfts), 2) if ttfts else None,
            "ttft_med_s": round(statistics.median(ttfts), 2) if ttfts else None,
            "ttft_max_s": round(max(ttfts), 2) if ttfts else None,
            "streams": [
                {
                    "idx": i,
                    "prompt_n": r.get("prompt_n"),
                    "cache_n": r.get("cache_n"),
                    "written_n": r.get("written_n"),
                    "ttft_s": r.get("ttft_s"),
                    "wall_s": r.get("wall_s"),
                    "cli_write_tps": r.get("cli_write_tps"),
                    "finish": r.get("finish"),
                }
                if r is not None else {"idx": i, "error": errors[i]}
                for i, r in enumerate(results)
            ],
            "_raw_results": results,
        }
