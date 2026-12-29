#!/usr/bin/env python3
"""Programmatic summarizer for all Qwen4-35B-A3B Strata + llama.cpp benchmark artifacts.
Reads raw JSON/JSONL/telemetry logs directly (zero manual transcription) and prints
verified markdown tables + audit integrity checks.
"""
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent / "results/strata"
OLD_ACC = pathlib.Path(__file__).resolve().parent.parent.parent / "results/bf16-vs-q4/raw/results"

TASK_SUFFIXES = [
    "-breakout3k-r1", "-breakout3k-r2", "-story", "-question",
    "-sum8k-r1", "-sum8k-r2", "-ctx2k", "-ctx8k", "-ctx16k",
    "-ctx29k", "-ctx62k", "-ctx100k", "-needle29k", "-needle100k", "-he10-sanity",
]


def load_jsonl(path: pathlib.Path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def parse_stream_bw(path: pathlib.Path):
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if "threads=" in line and "triad_gbps=" in line:
            parts = dict(kv.split("=") for kv in line.split() if "=" in kv)
            out[int(parts["threads"])] = float(parts["triad_gbps"])
    return out


def parse_health_active(path: pathlib.Path):
    """Aggregate health.jsonl strictly over active GPU inference samples (gpu_util > 5)."""
    by_suite = {}
    for r in load_jsonl(path):
        lbl = r.get("label") or r.get("run") or ""
        for suf in TASK_SUFFIXES:
            if lbl.endswith(suf):
                lbl = lbl[:-len(suf)]
                break
        by_suite.setdefault(lbl, []).append(r)

    stats = {}
    for suite, rows in by_suite.items():
        if not suite:
            continue
        act = [r for r in rows if (r.get("gpu_util_pct") or r.get("gpu_util") or 0) > 5]
        all_swaps = [r.get("swap_used_gib") or r.get("swap_gb") or 0.0 for r in rows]
        if not act:
            continue
        v_key = "vram_used_mib" if "vram_used_mib" in act[0] else "mem_used_mib"
        p_key = "gpu_power_w" if "gpu_power_w" in act[0] else "power_w"
        u_key = "gpu_util_pct" if "gpu_util_pct" in act[0] else "gpu_util"
        ram_key = "ram_used_gib" if "ram_used_gib" in act[0] else "mem_used_gb"
        vrams = [r[v_key] for r in act if r.get(v_key) is not None]
        pwrs = [r[p_key] for r in act if r.get(p_key) is not None]
        utils = [r[u_key] for r in act if r.get(u_key) is not None]
        rams = [r[ram_key] for r in act if r.get(ram_key) is not None]
        stats[suite] = {
            "n_act": len(act),
            "vram_max_gib": round(max(vrams) / 1024.0, 2) if vrams else None,
            "ram_max_gib": round(max(rams), 1) if rams else None,
            "swap_max_gib": round(max(all_swaps), 2) if all_swaps else 0.0,
            "util_med": round(statistics.median(utils), 0) if utils else None,
            "pwr_med": round(statistics.median(pwrs), 1) if pwrs else None,
            "pwr_max": round(max(pwrs), 1) if pwrs else None,
        }
    return stats


def summarize_speed_folder(folder: str):
    rdir = ROOT / folder / "raw/results"
    sfile = rdir / "speed_summary.json"
    if not sfile.exists():
        print(f"## {folder}: MISSING speed_summary.json")
        return None
    d = json.loads(sfile.read_text())
    m = d["meta"]
    stream = parse_stream_bw(rdir / "stream_bw.txt")
    health = parse_health_active(rdir / "health.jsonl")

    gpu_fields = [x.strip() for x in str(m.get("gpu", "")).split(",")]
    gpu_name = gpu_fields[0] if gpu_fields else "?"
    pcie_max = f"PCIe Gen {gpu_fields[7]} x{gpu_fields[9]}" if len(gpu_fields) > 9 else "?"
    pcie_cur = f"Gen {gpu_fields[8]} x{gpu_fields[10]}" if len(gpu_fields) > 10 else "?"
    cpu_clean = str(m.get("cpu_model", "")).replace("Model name:", "").strip()
    s1 = stream.get(1)
    smax = max(stream.values()) if stream else None

    print(f"\n### {folder} — {gpu_name} ({m.get('physical_vram_gib')} GiB)")
    print(f"- **Host:** `{cpu_clean}` | **PCIe:** `{pcie_max}` (idle `{pcie_cur}`) | **STREAM Triad:** 1t=`{s1}` GB/s, peak=`{smax}` GB/s")

    # Verify cache_n == 0 across all speed runs
    runs = d["runs"]
    cache_hits = [r for r in runs if (r.get("cache_n") or 0) > 0]
    print(f"- **Integrity:** total_rows={len(runs)}, cache_n>0_violations={len(cache_hits)}")

    by_suite = {}
    for r in runs:
        by_suite.setdefault(r.get("suite"), []).append(r)

    print("| Suite | Breakout 3K | Story | 8K Read / Write | 2K→Max Read (tok/s) | Deep Decode (29K / 100K) | Needle (3/3) | Active Power (Med/Max) | Peak VRAM | RAM Max | Swap |")
    print("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")

    suite_out = []
    for suite, rows in by_suite.items():
        if len(rows) == 1 and "error" in rows[0]:
            print(f"| `{suite}` | ERROR: {rows[0]['error'][:60]} | | | | | | | | | |")
            continue

        def avg(task, key):
            vals = [x[key] for x in rows if x.get("task") == task and x.get(key) is not None]
            return round(statistics.mean(vals), 1) if vals else None

        b3 = avg("breakout_3k", "write_tps")
        b3_acc = avg("breakout_3k", "accept_pct")
        sty = avg("story", "write_tps")
        s8r = avg("summarize_8k", "read_tps")
        s8w = avg("summarize_8k", "write_tps")
        c2r = avg("ctx_2k_decode256", "read_tps")
        c8r = avg("ctx_8k_decode256", "read_tps")
        c16r = avg("ctx_16k_decode256", "read_tps")
        c29r = avg("ctx_29k_decode256", "read_tps")
        c29w = avg("ctx_29k_decode256", "write_tps")
        c62r = avg("ctx_62k_decode256", "read_tps")
        c62w = avg("ctx_62k_decode256", "write_tps")
        c100r = avg("ctx_100k_decode256", "read_tps")
        c100w = avg("ctx_100k_decode256", "write_tps")
        n29 = [x for x in rows if x.get("task") == "needle_29k"]
        n100 = [x for x in rows if x.get("task") == "needle_100k"]
        he10 = [x for x in rows if x.get("task") == "he10_sanity"]

        h = health.get(suite, {})
        def f1(v): return f"{v:.1f}" if v is not None else "—"
        b3_str = f"**{b3:.1f}**" + (f" ({b3_acc:.0f}%)" if b3_acc is not None else "") if b3 is not None else "—"
        s8_str = f"{f1(s8r)} / {f1(s8w)}"
        max_r = c100r if c100r is not None else c29r
        depth_lbl = "100K" if c100r is not None else "29K"
        read_str = f"{f1(c8r)} → {f1(max_r)} ({depth_lbl})"
        dec_str = f"{f1(c29w)}" + (f" / {f1(c100w)}" if c100w is not None else "")
        n_parts = []
        if n29:
            n_parts.append(f"29K {n29[0]['facts_found']}/3 ({n29[0]['ttft_s']:.1f}s)")
        if n100:
            n_parts.append(f"100K {n100[0]['facts_found']}/3 ({n100[0]['ttft_s']:.1f}s)")
        if he10:
            n_parts.append(f"HE10={he10[0]['passed']}/{he10[0]['total']}")
        n_str = " · ".join(n_parts) if n_parts else "—"
        pwr_str = f"{h['pwr_med']:.0f} / {h['pwr_max']:.0f} W ({h['util_med']:.0f}%)" if h.get("pwr_med") is not None else "—"
        vram_str = f"{h['vram_max_gib']:.2f} GiB" if h.get("vram_max_gib") is not None else "—"
        ram_str = f"{h['ram_max_gib']:.1f} G" if h.get("ram_max_gib") is not None else "—"
        swp_str = f"{h.get('swap_max_gib', 0.0):.1f} G"

        print(f"| `{suite}` | {b3_str} | {f1(sty)} | {s8_str} | {read_str} | {dec_str} | {n_str} | {pwr_str} | {vram_str} | {ram_str} | {swp_str} |")
        suite_out.append({
            "folder": folder, "gpu": gpu_name, "suite": suite, "b3": b3, "sty": sty,
            "s8r": s8r, "s8w": s8w, "c8r": c8r, "c16r": c16r, "c29r": c29r, "c29w": c29w,
            "c62r": c62r, "c62w": c62w, "c100r": c100r, "c100w": c100w, "health": h,
        })
    return suite_out


def summarize_accuracy():
    rdir = ROOT / "accuracy/raw/results"
    sfile = rdir / "accuracy_summary.json"
    print("\n## ACCURACY SHOOTOUT")
    if not sfile.exists():
        print("  (accuracy_summary.json not downloaded yet)")
        return
    d = json.loads(sfile.read_text())
    m = d.get("meta", {})
    print(f"- **GPU:** `{m.get('gpu')}` | **CPU:** `{str(m.get('cpu_model','')).replace('Model name:','').strip()}`")

    print("\n| Variant | HumanEval (164, temp=0) | AIME 2024 avg@3 (32K, temp=1.0) | Per-Seed AIME | Trunc / Wrong | Avg AIME Tok | Multi-Hop (64K/126K) | Breakout HTML (`node --check`) |")
    print("|---|---:|---:|---|---:|---:|---:|---|")
    all_models = list(dict.fromkeys(
        list(d.get("humaneval", {}).keys())
        + list(d.get("aime2024", {}).keys())
        + list(d.get("multihop", {}).keys())
    ))
    for k in all_models:
        he = d.get("humaneval", {}).get(k, {})
        ai = d.get("aime2024", {}).get(k, {})
        mh = d.get("multihop", {}).get(k, [])
        br = d.get("breakout", {}).get(k, {})
        if isinstance(he, dict) and "passed" in he:
            he_s = f"**{he['passed']}/{he['total']} ({he['pass_at_1_pct']:.2f}%)** @ {he['weighted_write_tps']:.1f} tok/s (trunc={he.get('truncated',0)})"
        else:
            he_s = str(he.get("error", "—"))[:40] if isinstance(he, dict) else "—"
        if isinstance(ai, dict) and "avg_at_3_correct" in ai:
            seeds = ai.get("per_seed", {})
            seed_s = ", ".join(f"s{sk}:{sv['correct']}/30" for sk, sv in sorted(seeds.items()))
            tot_tr = ai.get("total_truncated", 0)
            tot_wr = ai.get("total_wrong_finished", 0)
            avg_tok = ai.get("avg_finished_tokens", 0)
            ai_s = f"**{ai['avg_at_3_correct']:.2f}/30 ({ai['avg_at_3_pct']:.2f}%)** @ {ai['weighted_write_tps']:.1f} tok/s"
        else:
            ai_s, seed_s, tot_tr, tot_wr, avg_tok = "—", "—", 0, 0, 0
        if isinstance(mh, list) and mh:
            mh_pass = sum(1 for t in mh if t.get("both_ok"))
            mh_s = f"**{mh_pass}/{len(mh)}**"
        else:
            mh_s = "—"
        if isinstance(br, dict) and "written" in br:
            ok_br = br.get("node_syntax_ok") and br.get("has_closing_html")
            br_s = f"{'✓' if ok_br else '✗'} ({br.get('lines')}L, {br.get('written')} tok @ {br.get('write_tps')} tok/s, {br.get('finish')})"
        else:
            br_s = "—"
        print(f"| `{k}` | {he_s} | {ai_s} | {seed_s} | {tot_tr} trunc / {tot_wr} wrong | {avg_tok:.0f} | {mh_s} | {br_s} |")

    # Inspect any Multi-Hop failures
    for k, mh in d.get("multihop", {}).items():
        if not isinstance(mh, list):
            continue
        for t in mh:
            if not t.get("both_ok"):
                print(f"  [Multi-Hop MISS] {k} depth={t.get('depth')} trial={t.get('trial')}: expected={t.get('exp_code')}|{t.get('exp_sum')} got={t.get('parsed_code')}|{t.get('parsed_sum')} 6nums={t.get('all_6_nums_listed')} finish={t.get('finish')} tail={str(t.get('reply_tail',''))[-160:]!r}")


if __name__ == "__main__":
    summarize_accuracy()
    for folder in ["speed-real-8gb", "speed-real-12gb", "speed-16gb", "speed-16gb-rematch", "speed-24gb", "speed-capped-12-8gb"]:
        summarize_speed_folder(folder)
