#!/usr/bin/env python3
"""
Live RunPod GPU stock poller & idempotent dispatcher for 12 GB + 32 GB RAM
Multi-Stream Benchmarks.

Tiers:
  - ampere_12gb      : Real physical 12 GB Ampere (RTX 3080 Ti, >=32 GB RAM)     [max $0.45/hr]
  - ada_12gb         : Real physical 12 GB Ada (RTX 4070 Ti, >=32 GB RAM)        [max $0.55/hr]
  - blackwell_16gb   : Real physical 16 GB Blackwell (RTX 5080, >=32 GB RAM)     [max $0.55/hr]
                       (Smallest real Blackwell GPU in RunPod's 46-SKU catalog;
                        supports optional --vram-cap-gib 12 if requested)
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

GQL_URL = "https://api.runpod.io/graphql"
ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"

UPLOAD_FILES = [
    "pod_setup.sh",
    "prepare_corpora.py",
    "telemetry.py",
    "client.py",
    "engines.py",
    "multi_stream_bench.py",
    "run_pod_suite.py",
]

TIER_SPECS = {
    "ampere_12gb": {
        "tier": "ampere_12gb",
        "gpus": ["NVIDIA GeForce RTX 3080 Ti"],
        "max_price": 0.45,
        "engines": "ninfer,strata",
        "image": "runpod/base:3.1.1-ubuntu2404",
        "min_cuda": "12.2",
        "disk": 85,
        "min_ram": 32,
        "min_vcpu": 4,
        "min_pcie_gen": 3,
        "min_pcie_width": 8,
        "ram_cap_gib": 26.5,
        "vram_cap_gib": None,
    },
    "ada_12gb": {
        "tier": "ada_12gb",
        "gpus": ["NVIDIA GeForce RTX 4070 Ti"],
        "max_price": 0.55,
        "engines": "ninfer,strata,basalt",
        "image": "runpod/base:3.1.1-ubuntu2404",
        "min_cuda": "12.2",
        "disk": 85,
        "min_ram": 32,
        "min_vcpu": 4,
        "min_pcie_gen": 3,
        "min_pcie_width": 8,
        "ram_cap_gib": 26.5,
        "vram_cap_gib": None,
    },
    "blackwell_5080_dual": {
        "tier": "blackwell_5080_dual",
        "gpus": ["NVIDIA GeForce RTX 5080"],
        "max_price": 0.55,
        "engines": "ninfer,strata,basalt",
        "disk": 85,
        "min_ram": 32,
        "min_vcpu": 4,
        "min_pcie_gen": 3,
        "min_pcie_width": 8,
        "ram_cap_gib": 26.5,
        "vram_modes": "12,native",
    },
    "blackwell_16gb": {
        "tier": "blackwell_16gb",
        "gpus": ["NVIDIA GeForce RTX 5080"],
        "max_price": 0.55,
        "engines": "ninfer,strata,basalt",
        "disk": 120,
        "min_ram": 32,
        "min_vcpu": 6,
        "min_pcie_gen": 3,
        "min_pcie_width": 8,
        "ram_cap_gib": 26.5,
        "vram_cap_gib": None,
    },
    "blackwell_12gb_cap": {
        "tier": "blackwell_12gb_cap",
        "gpus": ["NVIDIA GeForce RTX 5080"],
        "max_price": 0.55,
        "engines": "ninfer,strata,basalt",
        "disk": 120,
        "min_ram": 32,
        "min_vcpu": 6,
        "min_pcie_gen": 4,
        "min_pcie_width": 16,
        "ram_cap_gib": 26.5,
        "vram_cap_gib": 12.0,
    },
}


def query_live_stock():
    q = """
    query {
      gpuTypes {
        id
        memoryInGb
        securePrice
        communityPrice
        secLow: lowestPrice(input: {gpuCount: 1, secureCloud: true}) { stockStatus uninterruptablePrice }
        commLow: lowestPrice(input: {gpuCount: 1, secureCloud: false}) { stockStatus uninterruptablePrice }
      }
    }
    """
    req = urllib.request.Request(
        GQL_URL,
        data=json.dumps({"query": q}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode())
    out = {}
    for g in (data.get("data") or {}).get("gpuTypes") or []:
        sl = g.get("secLow") or {}
        cl = g.get("commLow") or {}
        out[g["id"]] = {
            "vram": g.get("memoryInGb"),
            "sec_price": g.get("securePrice"),
            "sec_stock": sl.get("stockStatus"),
            "comm_price": g.get("communityPrice"),
            "comm_stock": cl.get("stockStatus"),
        }
    return out


def pick_best_offer(spec, stock):
    offers = []
    for gid in spec["gpus"]:
        info = stock.get(gid)
        if not info:
            continue
        if info["comm_stock"] and info["comm_price"] and info["comm_price"] <= spec["max_price"]:
            offers.append((info["comm_price"], "COMMUNITY", gid, info["comm_stock"]))
        if info["sec_stock"] and info["sec_price"] and info["sec_price"] <= spec["max_price"]:
            offers.append((info["sec_price"], "SECURE", gid, info["sec_stock"]))
    offers.sort(key=lambda x: x[0])
    return offers[0] if offers else None


def status_path(tier):
    return RESULTS / tier / "status.json"


def load_status(tier):
    p = status_path(tier)
    if p.exists():
        st = json.loads(p.read_text())
        if st.get("status") == "running" and st.get("pid"):
            try:
                os.kill(int(st["pid"]), 0)
            except OSError:
                st["status"] = "failed"
                st["note"] = "launcher exited unexpectedly"
                save_status(tier, st)
        return st
    return {"tier": tier, "status": "pending"}


def save_status(tier, st):
    p = status_path(tier)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=2))
    tmp.replace(p)


def run_tier(spec, offer, models, pubkey, privkey):
    price, cloud, gid, _ = offer
    tier = spec["tier"]
    out_dir = RESULTS / tier
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = "/root/msbench/scripts"
    if spec.get("vram_modes"):
        vram_flag = f"--vram-modes {spec['vram_modes']}"
    elif spec.get("vram_cap_gib"):
        vram_flag = f"--vram-cap-gib {spec['vram_cap_gib']}"
    else:
        vram_flag = ""
    remote_cmd = (
        f"bash {remote_dir}/pod_setup.sh --engines {spec['engines']} --work /root/msbench "
        f"&& python3 {remote_dir}/run_pod_suite.py --tier {tier} --work /root/msbench "
        f"--ram-cap-gib {spec['ram_cap_gib']} {vram_flag} --models {models} "
        f"&& tar -czf /root/msbench/artifacts.tar.gz -C /root/msbench results logs"
    )
    cmd = [
        sys.executable, str(SCRIPTS / "runpod_job.py"),
        "--pubkey", str(pubkey),
        "--privkey", str(privkey),
        "--name", f"ms12gb-{tier}",
        "--gpu-id", gid,
        "--cloud", cloud,
        "--disk", str(spec["disk"]),
        "--min-ram", str(spec["min_ram"]),
        "--min-vcpu", str(spec["min_vcpu"]),
        "--min-cuda", str(spec.get("min_cuda", "12.8")),
        "--min-pcie-gen", str(spec["min_pcie_gen"]),
        "--min-pcie-width", str(spec["min_pcie_width"]),
        "--max-pcie-rerolls", "3",
        "--retry-seconds", "30",
        "--remote-dir", remote_dir,
        "--remote-cmd", remote_cmd,
        "--remote-artifact", "/root/msbench/artifacts.tar.gz",
        "--local-dest", str(out_dir),
    ]
    if spec.get("image"):
        cmd += ["--image", spec["image"]]
    for fn in UPLOAD_FILES:
        cmd += ["--upload", str(SCRIPTS / fn)]

    log_file = out_dir / "launcher.log"
    st = {
        "tier": tier,
        "status": "running",
        "pid": os.getpid(),
        "gpu": gid,
        "cloud": cloud,
        "price": price,
        "models": models,
        "log": str(log_file),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_status(tier, st)
    print(f"=== LAUNCHING {tier} on {gid} ({cloud} ${price:.2f}/hr) -> {log_file} ===", flush=True)
    with open(log_file, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
    st["status"] = "done" if rc == 0 else "failed"
    st["rc"] = rc
    st["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_status(tier, st)
    print(f"=== FINISHED {tier}: status={st['status']} rc={rc} ===", flush=True)
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiers", default="ampere_12gb", help="Comma-separated tiers to check/poll/launch")
    p.add_argument("--models", default="mistral5,qwen4,glimmer15")
    p.add_argument("--check", action="store_true", help="One-shot stock check")
    p.add_argument("--launch", action="store_true", help="One-shot check & launch if available")
    p.add_argument("--poll", action="store_true", help="Continuously poll until all target tiers finish or timeout")
    p.add_argument("--interval-s", type=int, default=60)
    p.add_argument("--max-hours", type=float, default=6.0)
    p.add_argument("--pubkey", default="~/.ssh/id_ed25519.pub")
    p.add_argument("--privkey", default="~/.ssh/id_ed25519")
    args = p.parse_args()

    tier_list = [t.strip() for t in args.tiers.split(",") if t.strip()]
    for t in tier_list:
        if t not in TIER_SPECS:
            print(f"ERROR: unknown tier {t!r} (valid: {list(TIER_SPECS)})", file=sys.stderr)
            sys.exit(2)

    deadline = time.time() + args.max_hours * 3600
    poll_count = 0
    while True:
        poll_count += 1
        try:
            stock = query_live_stock()
        except Exception as e:
            print(f"[poll #{poll_count}] GraphQL error: {e}", flush=True)
            if not args.poll or time.time() >= deadline:
                sys.exit(1)
            time.sleep(args.interval_s)
            continue

        now = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        if poll_count == 1 or poll_count % 10 == 0 or args.check:
            print(f"\n[poll #{poll_count} @ {now}]", flush=True)
            print(f"{'Tier':20s} | {'Status':10s} | {'Live RunPod Offer'}", flush=True)
            print("-" * 82, flush=True)

        remaining = 0
        for t in tier_list:
            spec = TIER_SPECS[t]
            st = load_status(t)
            status = st.get("status", "pending")
            offer = pick_best_offer(spec, stock)
            offer_str = f"{offer[2]} ({offer[1]} ${offer[0]:.2f}/hr, {offer[3]})" if offer else "OUT OF STOCK"
            if poll_count == 1 or poll_count % 10 == 0 or args.check or offer:
                print(f"{t:20s} | {status:10s} | {offer_str}", flush=True)

            if status == "done":
                continue
            remaining += 1
            if (args.launch or args.poll) and status in ("pending", "failed") and offer:
                if not os.environ.get("RUNPOD_API_KEY", "").strip():
                    print("ERROR: RUNPOD_API_KEY env var missing", file=sys.stderr)
                    sys.exit(2)
                rc = run_tier(
                    spec, offer, args.models,
                    pathlib.Path(args.pubkey).expanduser(),
                    pathlib.Path(args.privkey).expanduser(),
                )
                if rc == 0:
                    remaining -= 1
                else:
                    print(f"[{t}] Launch returned rc={rc}.", flush=True)
                    if args.poll:
                        time.sleep(args.interval_s)

        if not args.poll:
            break
        if remaining == 0:
            print(f"\nAll requested tiers complete: {tier_list}", flush=True)
            break
        if time.time() >= deadline:
            print(f"\nPolling deadline ({args.max_hours}h) reached; {remaining} tier(s) still pending.", flush=True)
            break
        time.sleep(args.interval_s)


if __name__ == "__main__":
    main()
