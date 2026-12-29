#!/usr/bin/env python3
"""
Parse and verify all multi-stream benchmark JSONL datasets + hardware profiles + telemetry
(disk_mb_s, swap_gb, needle recall) across all 5 hardware tiers.
"""
import glob
import json
import pathlib
import statistics

ROOT = pathlib.Path(__file__).resolve().parent.parent / "results/raw"

TIERS = [
    ("ampere_3080ti_12gb", ROOT / "vast_ampere_3080ti_12gb/raw/results"),
    ("ada_4070ti_12gb", ROOT / "vast_ada_4070ti_12gb/raw/results"),
    ("blackwell_5070_12gb", ROOT / "vast_blackwell_5070_12gb/raw/results"),
    ("blackwell_5080_dual", ROOT / "blackwell_5080_dual/raw/results"),
    ("ember_5070ti_16gb", ROOT / "vast_ember_5070ti_16gb/raw/results"),
]


def load_telemetry_summary(res_dir, run_id):
    p = res_dir / f"telemetry-{run_id}.jsonl"
    if not p.exists():
        return {}
    rows = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    if not rows:
        return {}
    ds = [r.get("disk_mb_s") or 0.0 for r in rows]
    sw = [r.get("swap_gb") or 0.0 for r in rows]
    vr = [r.get("vram_used_mib") for r in rows if r.get("vram_used_mib") is not None]
    pw = [r.get("gpu_power_w") for r in rows if r.get("gpu_power_w") is not None]
    return {
        "disk_avg_mb_s": round(sum(ds) / len(ds), 1),
        "disk_max_mb_s": round(max(ds), 1),
        "swap_max_gb": round(max(sw), 2),
        "vram_peak_mib": round(max(vr), 0) if vr else None,
        "power_avg_w": round(sum(pw) / len(pw), 1) if pw else None,
    }


def main():
    summary = {"tiers": {}, "rows": []}
    for tier, rdir in TIERS:
        if not rdir.exists():
            print(f"[PENDING] {tier}: {rdir} not yet extracted")
            continue
        hp = rdir / "host_profile.json"
        meta_p = rdir.parent.parent / "run_meta.json"
        summary["tiers"][tier] = {
            "host_profile": json.loads(hp.read_text()) if hp.exists() else {},
            "run_meta": json.loads(meta_p.read_text()) if meta_p.exists() else {},
        }
        ms_files = sorted(rdir.glob("ms-*.jsonl"))
        print(f"\n==================== {tier} ({len(ms_files)} runs) ====================")
        for fp in ms_files:
            run_id = fp.stem[3:]
            tel = load_telemetry_summary(rdir, run_id)
            phases = {}
            meta = {}
            for line in fp.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                meta = {
                    "tier": tier,
                    "run_id": rec.get("run_id"),
                    "gpu": rec.get("gpu"),
                    "vram_gb": rec.get("vram_gb"),
                    "family": rec.get("family"),
                    "engine": rec.get("engine"),
                    "pack": rec.get("pack"),
                    "kv": rec.get("kv"),
                    "c": rec.get("configured_concurrency"),
                    "ctx": rec.get("configured_per_stream_ctx"),
                    "notes": rec.get("notes", ""),
                }
                phases[rec["phase"]] = rec

            # Extract canonical metrics
            b1 = phases.get("burst_4k_c1", {})
            bc = phases.get(f"burst_4k_c{meta.get('c')}", {})
            mt1 = next((v for k, v in phases.items() if k.startswith("multiturn_t1_")), {})
            mt2 = next((v for k, v in phases.items() if k.startswith("multiturn_t2_")), {})
            mx = next((v for k, v in phases.items() if k.startswith("maxctx_needle_")), {})
            n_pass = sum(s.get("content_passed", 0) for s in (mx.get("needle_scores") or []))
            n_tot = sum(s.get("total", 0) for s in (mx.get("needle_scores") or []))

            row = {
                **meta,
                "agg_ctx": (meta.get("c") or 0) * (meta.get("ctx") or 0),
                "c1_4k_tg": b1.get("agg_decode_tps"),
                "c1_4k_ttft": b1.get("ttft_med_s"),
                "cc_4k_agg_tg": bc.get("agg_decode_tps"),
                "cc_4k_per_med": bc.get("per_stream_decode_med"),
                "cc_4k_ttft_med": bc.get("ttft_med_s"),
                "cc_4k_wall": bc.get("batch_wall_s"),
                "mt1_pp": mt1.get("agg_prefill_tps"),
                "mt1_ttft_med": mt1.get("ttft_med_s"),
                "mt2_agg_tg": mt2.get("agg_decode_tps"),
                "mt2_per_med": mt2.get("per_stream_decode_med"),
                "mt2_ttft_med": mt2.get("ttft_med_s"),
                "mt2_wall": mt2.get("batch_wall_s"),
                "mt2_speedup": mt2.get("ttft_speedup_x"),
                "maxctx_pp": mx.get("agg_prefill_tps"),
                "maxctx_per_med": mx.get("per_stream_decode_med"),
                "maxctx_live_tok": mx.get("aggregate_live_tokens_target"),
                "needles": f"{n_pass}/{n_tot}" if n_tot else "n/a",
                "needles_ok": mx.get("all_needles_ok"),
                **tel,
            }
            summary["rows"].append(row)
            print(
                f"  {run_id:38s} | C={row['c']}x{row['ctx']//1024:3d}K | "
                f"C1={str(row['c1_4k_tg']):5s} | 4K_agg={str(row['cc_4k_agg_tg']):5s}({str(row['cc_4k_per_med']):5s}/s) | "
                f"MT2={str(row['mt2_agg_tg']):5s}({str(row['mt2_per_med']):5s}/s, {str(row['mt2_ttft_med']):4s}s, {str(row['mt2_speedup']):4s}x) | "
                f"Ndl={row['needles']:5s} | dsk={row.get('disk_avg_mb_s')}MB/s swp={row.get('swap_max_gb')}G"
            )

    out_p = ROOT.parent / "master_multi_stream_data.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {len(summary['rows'])} summary rows -> {out_p}")


if __name__ == "__main__":
    main()
