#!/usr/bin/env python3
"""
Parse downloaded RTX PRO 6000 raw benchmark artifacts into:
  - llama-bench.csv (same schema as Mac mini)
  - server-tests.csv (same schema as Mac mini)
  - qwen4-rtx6000-benchmarks.md (including head-to-head Mac mini M4 Pro comparison)
"""
import csv
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent.parent / "results/rtx6000-pro"
RAW = ROOT / "raw"
SWEEP = RAW / "sweep"
BASE = RAW / "baseline"


def load_jsonl(p):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def build_llama_bench_csv():
    winner_info = json.loads((SWEEP / "winner.json").read_text()) if (SWEEP / "winner.json").exists() else {"winner": "winner", "flags": []}
    win_lbl = f"Winner ({' '.join(winner_info.get('flags', []))})"
    mapping = [
        ("Baseline", "s1-baseline.jsonl"),
        ("Flash attention off", "s2-fa-off.jsonl"),
        ("-ub 1024", "s2-ub1024.jsonl"),
        ("-b 4096", "s2-b4096.jsonl"),
        ("-b 4096 -ub 1024", "s2-b4096-ub1024.jsonl"),
        ("-b 4096 -ub 2048", "s2-b4096-ub2048.jsonl"),
        ("q8_0 KV", "s2-kv-q8.jsonl"),
        ("PLE on CPU (Mac flags)", "s2-ple-cpu.jsonl"),
        (win_lbl, "s3-winner.jsonl"),
    ]
    rows = []
    for label, fn in mapping:
        for d in load_jsonl(SWEEP / fn):
            fa = "auto (on)" if d.get("flash_attn") == -1 else ("on" if d.get("flash_attn") == 1 else "off")
            test = f"read {d['n_prompt']}" if d["n_prompt"] else f"write {d['n_gen']}"
            rows.append({
                "setting": label,
                "context_filled": d["n_depth"],
                "test": test,
                "tokens_per_s": round(d["avg_ts"], 2),
                "stddev": round(d["stddev_ts"], 2),
                "runs": len(d.get("samples_ts") or []) or 3,
                "batch": d["n_batch"],
                "ubatch": d["n_ubatch"],
                "kv_type": d["type_k"],
                "flash_attention": fa,
            })
    out = ROOT / "llama-bench.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "context_filled", "test", "tokens_per_s", "stddev", "runs", "batch", "ubatch", "kv_type", "flash_attention"])
        w.writeheader()
        w.writerows(rows)
    return rows


def build_server_tests_csv():
    rows = []
    for d in load_jsonl(BASE / "results.jsonl"):
        if d["test"] == "warmup":
            continue
        rows.append({
            "group": "Baseline prompts",
            "test": d["test"],
            "run": d["tag"],
            "drafts": 0,
            "prompt_tokens": d.get("prompt_tokens"),
            "reused_tokens": d.get("cached", 0),
            "first_word_s": round(d["ttft"], 3) if d.get("ttft") is not None else "",
            "total_s": round(d["total"], 2) if d.get("total") is not None else "",
            "read_tps": round(d["read_tps"], 1) if d.get("read_tps") is not None else "",
            "reply_tokens": d.get("reply_tokens"),
            "write_tps": round(d["write_tps"], 1) if d.get("write_tps") is not None else "",
            "drafts_accepted": "",
            "finish": d.get("finish", ""),
        })
    for d in load_jsonl(SWEEP / "stage4.jsonl"):
        if d["test"] == "warm-up":
            continue
        step = d["step"]
        drafts = d.get("drafts", 0)
        p_tot = (d.get("read") or 0) + (d.get("reused") or 0)
        rows.append({
            "group": step,
            "test": d["test"],
            "run": 1,
            "drafts": drafts,
            "prompt_tokens": p_tot,
            "reused_tokens": d.get("reused", 0),
            "first_word_s": d.get("ttft", ""),
            "total_s": d.get("total", ""),
            "read_tps": d.get("read_tps", ""),
            "reply_tokens": d.get("written", ""),
            "write_tps": d.get("write_tps", ""),
            "drafts_accepted": d.get("accept") if d.get("accept") is not None else "",
            "finish": d.get("finish", ""),
        })
    out = ROOT / "server-tests.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "test", "run", "drafts", "prompt_tokens", "reused_tokens", "first_word_s", "total_s", "read_tps", "reply_tokens", "write_tps", "drafts_accepted", "finish"])
        w.writeheader()
        w.writerows(rows)
    return rows


def summarize_health():
    by_run = {}
    for d in load_jsonl(SWEEP / "health.jsonl"):
        by_run.setdefault(d["run"], []).append(d)
    out = []
    for run, rs in by_run.items():
        vram = [r["vram_used_mib"] / 1024 for r in rs if r.get("vram_used_mib") is not None]
        pwr = [r["gpu_power_w"] for r in rs if r.get("gpu_power_w") is not None]
        tmp = [r["gpu_temp_c"] for r in rs if r.get("gpu_temp_c") is not None]
        rss = [r["rss_gib"] for r in rs if r.get("rss_gib") is not None]
        swp = [r["swap_gb"] for r in rs if r.get("swap_gb") is not None]
        dsk = [r["disk_mb_s"] for r in rs if r.get("disk_mb_s") is not None]
        dur = (rs[-1]["t"] - rs[0]["t"]) if len(rs) > 1 else 0
        out.append({
            "run": run,
            "dur_s": round(dur, 1),
            "peak_vram_gib": round(max(vram), 1) if vram else None,
            "peak_power_w": round(max(pwr), 0) if pwr else None,
            "med_power_w": round(statistics.median(pwr), 0) if pwr else None,
            "peak_temp_c": round(max(tmp), 0) if tmp else None,
            "peak_rss_gib": round(max(rss), 1) if rss else None,
            "max_swap_gb": round(max(swp), 2) if swp else 0.0,
            "peak_disk_mb_s": round(max(dsk), 0) if dsk else 0.0,
        })
    return out


def main():
    lb = build_llama_bench_csv()
    st = build_server_tests_csv()
    hl = summarize_health()
    print(f"Wrote llama-bench.csv ({len(lb)} rows), server-tests.csv ({len(st)} rows), health groups ({len(hl)})")
    for h in hl:
        print(f"  {h['run']:48s} | {h['dur_s']:5.1f}s | VRAM {h['peak_vram_gib']} GiB | Pwr {h['med_power_w']}/{h['peak_power_w']} W | {h['peak_temp_c']} C | RSS {h['peak_rss_gib']} GiB")


if __name__ == "__main__":
    main()
