#!/usr/bin/env python3
"""
Live RunPod GPU stock watcher & idempotent tier dispatcher for Muse Glimmer 1.5 30B.

Uses per-tier state files (`results/<tier>/status.json`) so multiple tiers can launch
and run safely in parallel with zero race conditions. Reads RUNPOD_API_KEY from env
automatically (optional --key-file override).

Target GPUs:
  - real_12gb       : RTX 3080 Ti (12G) or RTX 4070 Ti (12G)          [max $0.45/hr]
  - blackwell_16gb  : RTX 5080 (16G)                                  [max $0.55/hr]
  - real_10gb       : RTX 3080 (10G)                                  [max $0.25/hr]
  - real_8gb        : RTX 3070 (8G)                                   [max $0.20/hr]
  - blackwell_32gb  : RTX PRO 4500 Blackwell (32G) or RTX 5090        [max $0.85/hr]
  - ampere_24gb     : RTX 3090 (24G) / RTX A5000 (24G) / A4500 (20G)  [max $0.35/hr]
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
    "prepare_datasets.py",
    "telemetry.py",
    "client.py",
    "engines.py",
    "quality_eval.py",
    "speed_and_ctx_bench.py",
    "run_tier_pod.py",
]

TIER_SPECS = [
    {
        "tier": "real_12gb",
        "priority": 1,
        "gpus": ["NVIDIA GeForce RTX 3080 Ti", "NVIDIA GeForce RTX 4070 Ti"],
        "max_price": 0.45,
        "engines": "strata,ninfer,strata_sm86,llama",
        "disk": 60,
        "min_ram": 16,
        "min_vcpu": 2,
    },
    {
        "tier": "blackwell_16gb",
        "priority": 2,
        "gpus": ["NVIDIA GeForce RTX 5080"],
        "max_price": 0.55,
        "engines": "basalt,ninfer,strata,llama",
        "disk": 90,
        "min_ram": 24,
        "min_vcpu": 4,
    },
    {
        "tier": "real_10gb",
        "priority": 3,
        "gpus": ["NVIDIA GeForce RTX 3080"],
        "max_price": 0.25,
        "engines": "strata,ninfer,llama",
        "disk": 80,
        "min_ram": 24,
        "min_vcpu": 4,
    },
    {
        "tier": "real_8gb",
        "priority": 4,
        "gpus": ["NVIDIA GeForce RTX 3070"],
        "max_price": 0.20,
        "engines": "strata,llama",
        "disk": 50,
        "min_ram": 16,
        "min_vcpu": 4,
        "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu2204",
    },
    {
        "tier": "blackwell_32gb",
        "priority": 5,
        "gpus": ["NVIDIA RTX PRO 4500 Blackwell", "NVIDIA GeForce RTX 5090"],
        "max_price": 0.85,
        "engines": "basalt,ninfer,strata",
        "disk": 120,
        "min_ram": 48,
        "min_vcpu": 8,
    },
    {
        "tier": "ampere_24gb",
        "priority": 6,
        "gpus": ["NVIDIA GeForce RTX 3090", "NVIDIA RTX A5000", "NVIDIA RTX A4500"],
        "max_price": 0.35,
        "engines": "strata,ninfer,strata_sm86,llama",
        "disk": 70,
        "min_ram": 24,
        "min_vcpu": 4,
    },
]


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


def tier_status_path(tier):
    return RESULTS / tier / "status.json"


def load_tier_status(tier):
    p = tier_status_path(tier)
    if p.exists():
        st = json.loads(p.read_text())
        # Detect stale running PID
        if st.get("status") == "running" and st.get("pid"):
            try:
                os.kill(int(st["pid"]), 0)
            except OSError:
                st["status"] = "failed"
                st["note"] = "launcher process exited unexpectedly"
                save_tier_status(tier, st)
        return st
    return {"tier": tier, "status": "pending"}


def save_tier_status(tier, st):
    p = tier_status_path(tier)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=2))
    tmp.replace(p)


def run_tier_blocking(spec, offer, key_file, pubkey, privkey, attach_pod=""):
    price, cloud, gid, _ = offer
    tier = spec["tier"]
    out_dir = RESULTS / tier
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = "/root/glimmerbench/scripts"
    remote_cmd = (
        f"bash {remote_dir}/pod_setup.sh --engines {spec['engines']} --work /root/glimmerbench "
        f"&& python3 {remote_dir}/run_tier_pod.py --tier {tier} --work /root/glimmerbench "
        f"&& tar -czf /root/glimmerbench/artifacts.tar.gz -C /root/glimmerbench results logs"
    )
    cmd = [
        sys.executable, str(SCRIPTS / "runpod_job.py"),
        "--pubkey", str(pubkey),
        "--privkey", str(privkey),
        "--name", f"glimmer15-{tier}",
        "--gpu-id", gid,
        "--cloud", cloud,
        "--disk", str(spec["disk"]),
        "--min-ram", str(spec["min_ram"]),
        "--min-vcpu", str(spec["min_vcpu"]),
        "--min-pcie-gen", "0",
        "--min-pcie-width", "0",
        "--max-pcie-rerolls", "2",
        "--retry-seconds", "45",
        "--remote-dir", remote_dir,
        "--remote-cmd", remote_cmd,
        "--remote-artifact", "/root/glimmerbench/artifacts.tar.gz",
        "--local-dest", str(out_dir),
    ]
    if spec.get("image"):
        cmd += ["--image", spec["image"]]
    if attach_pod:
        cmd += ["--attach-pod", attach_pod]
    if key_file:
        cmd += ["--key-file", str(key_file)]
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
        "log": str(log_file),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_tier_status(tier, st)
    print(f"=== LAUNCHING {tier} on {gid} ({cloud} ${price:.2f}/hr) -> {log_file} ===", flush=True)
    with open(log_file, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
    st["status"] = "done" if rc == 0 else "failed"
    st["rc"] = rc
    st["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_tier_status(tier, st)
    print(f"=== FINISHED {tier}: status={st['status']} rc={rc} ===", flush=True)
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="Report live stock & tier readiness")
    p.add_argument("--launch", action="store_true", help="Launch matching pending/failed tiers")
    p.add_argument("--tiers", default="", help="Optional comma-separated subset of tiers")
    p.add_argument("--max-concurrent", type=int, default=1, help="Max tiers to launch in this call")
    p.add_argument("--key-file", default="")
    p.add_argument("--pubkey", default="~/.ssh/id_ed25519.pub")
    p.add_argument("--privkey", default="~/.ssh/id_ed25519")
    p.add_argument("--attach-pod", default="", help="Re-attach a single --tiers target to an existing running pod ID")
    args = p.parse_args()

    if args.attach_pod:
        wanted = [t.strip() for t in args.tiers.split(",") if t.strip()]
        if len(wanted) != 1:
            print("ERROR: --attach-pod requires exactly one tier in --tiers", file=sys.stderr)
            sys.exit(2)
        spec = next((s for s in TIER_SPECS if s["tier"] == wanted[0]), None)
        if not spec:
            print(f"ERROR: unknown tier {wanted[0]}", file=sys.stderr)
            sys.exit(2)
        run_tier_blocking(
            spec,
            (spec["max_price"], "ATTACHED", spec["gpus"][0], "Attached"),
            args.key_file,
            pathlib.Path(args.pubkey).expanduser(),
            pathlib.Path(args.privkey).expanduser(),
            attach_pod=args.attach_pod,
        )
        return

    wanted = {t.strip() for t in args.tiers.split(",") if t.strip()}
    stock = query_live_stock()

    print(f"Live RunPod Target Check @ {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print(f"{'Tier':16s} | {'Status':10s} | {'Best Live Offer':54s}")
    print("-" * 86)

    actionable = []
    for spec in sorted(TIER_SPECS, key=lambda s: s["priority"]):
        t = spec["tier"]
        if wanted and t not in wanted:
            continue
        st = load_tier_status(t)
        status = st.get("status", "pending")
        offer = pick_best_offer(spec, stock)
        offer_str = f"{offer[2]} ({offer[1]} ${offer[0]:.2f}/hr, {offer[3]})" if offer else "NOT IN STOCK (within cap)"
        print(f"{t:16s} | {status:10s} | {offer_str}")
        if status in ("pending", "failed") and offer:
            actionable.append((spec, offer))

    if not args.launch:
        return

    has_key = bool((args.key_file and pathlib.Path(args.key_file).is_file()) or os.environ.get("RUNPOD_API_KEY", "").strip())
    if not has_key:
        print("ERROR: RUNPOD_API_KEY env var or --key-file required for --launch", file=sys.stderr)
        sys.exit(2)

    launched = 0
    for spec, offer in actionable:
        if launched >= args.max_concurrent:
            break
        run_tier_blocking(spec, offer, args.key_file, pathlib.Path(args.pubkey).expanduser(), pathlib.Path(args.privkey).expanduser())
        launched += 1

    print(f"Dispatch pass complete: launched={launched}, remaining_actionable={max(0, len(actionable) - launched)}")


if __name__ == "__main__":
    main()
