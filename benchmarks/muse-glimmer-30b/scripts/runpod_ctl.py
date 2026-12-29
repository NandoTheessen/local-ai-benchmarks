#!/usr/bin/env python3
"""
RunPod REST API v2 + GraphQL inventory lifecycle helper for Mistral 5 Nano benchmarks.
Reads API key from --key-file (never prints or logs it).

Commands:
  inventory   Query live GPU availability & Secure/Community pricing across 8..96 GB cards
  create      Create a pod with configurable GPU, CUDA min version, RAM, disk, and image
  wait        Wait for RUNNING + verified SSH_READY
  status      List all pods or inspect one pod
  delete      Delete a pod and confirm it no longer exists in GET /pods
  verify-zero Confirm zero active pods remain (safety gate)
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

REST_BASE = "https://api.runpod.io/v2"
GQL_URL = "https://api.runpod.io/graphql"
DEFAULT_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"


def rest_call(key, method, path, body=None):
    url = REST_BASE + path
    headers = {"Authorization": f"Bearer {key}", "User-Agent": "curl/8.0"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def gql_call(query):
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0",
    }
    req = urllib.request.Request(
        GQL_URL,
        data=json.dumps({"query": query}).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:300]
        raise RuntimeError(f"RunPod GraphQL HTTP {e.code}: {body}") from None


def cmd_inventory(_key, args):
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
    resp = gql_call(q)
    types = (resp.get("data") or {}).get("gpuTypes") or []
    rows = []
    for g in types:
        mem = g.get("memoryInGb") or 0
        if args.max_vram and mem > args.max_vram:
            continue
        if args.min_vram and mem < args.min_vram:
            continue
        sl = g.get("secLow") or {}
        cl = g.get("commLow") or {}
        rows.append(
            {
                "id": g["id"],
                "vram_gb": mem,
                "sec_price": g.get("securePrice"),
                "sec_stock": sl.get("stockStatus"),
                "comm_price": g.get("communityPrice"),
                "comm_stock": cl.get("stockStatus"),
            }
        )
    rows.sort(key=lambda r: (r["vram_gb"], r["comm_price"] or r["sec_price"] or 999))
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{'VRAM':>5} | {'GPU ID':44s} | {'Sec $/hr (Stock)':>18} | {'Comm $/hr (Stock)':>18}")
    print("-" * 95)
    for r in rows:
        sp = f"${r['sec_price']:.2f} ({r['sec_stock']})" if r["sec_price"] and r["sec_stock"] else "-"
        cp = f"${r['comm_price']:.2f} ({r['comm_stock']})" if r["comm_price"] and r["comm_stock"] else "-"
        if not args.all and sp == "-" and cp == "-":
            continue
        print(f"{r['vram_gb']:>4}G | {r['id']:44s} | {sp:>18} | {cp:>18}")


def cmd_create(key, args):
    pubkey = pathlib.Path(args.pubkey).expanduser().read_text().strip()
    clouds = [args.cloud] if args.cloud else ["SECURE", "COMMUNITY"]
    for cloud in clouds:
        payload = {
            "name": args.name,
            "image": args.image,
            "cloud": cloud,
            "gpu": {
                "id": args.gpu_id,
                "count": args.gpu_count,
                "minCudaVersion": args.min_cuda,
                "minRamPerGpu": args.min_ram,
                "minVcpuCountPerGpu": args.min_vcpu,
            },
            "disk": args.disk,
            "ports": ["22/tcp"],
            "startSsh": True,
            "env": {"PUBLIC_KEY": pubkey},
        }
        code, resp = rest_call(key, "POST", "/pods", payload)
        if code in (200, 201):
            pod_id = resp["id"]
            print(f"Created pod {pod_id} on {cloud} ({args.gpu_id}, disk={args.disk}GB, minRam={args.min_ram}GB)", flush=True)
            if args.state_file:
                pathlib.Path(args.state_file).write_text(json.dumps(resp, indent=2))
            return
        print(f"Create on {cloud} failed ({code}): {resp}", file=sys.stderr, flush=True)
    sys.exit(1)


def cmd_wait(key, args):
    t0 = time.time()
    while time.time() - t0 < args.timeout:
        code, pod = rest_call(key, "GET", f"/pods/{args.pod_id}")
        if code != 200:
            print(f"GET /pods/{args.pod_id} -> {code}: {pod}", file=sys.stderr, flush=True)
            time.sleep(5)
            continue
        status = pod.get("status") or pod.get("desiredStatus")
        ssh_direct = (pod.get("ssh") or {}).get("direct")
        print(f"  t+{time.time()-t0:5.1f}s status={status} direct={ssh_direct}", flush=True)
        if status == "RUNNING" and ssh_direct and ssh_direct.get("host") and ssh_direct.get("port"):
            host = ssh_direct["host"]
            port = str(ssh_direct["port"])
            user = ssh_direct.get("username", "root")
            rc = subprocess.run(
                [
                    "ssh",
                    "-i", str(pathlib.Path(args.privkey).expanduser()),
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ConnectTimeout=8",
                    "-o", "BatchMode=yes",
                    "-p", port,
                    f"{user}@{host}",
                    "echo SSH_READY",
                ],
                capture_output=True,
                text=True,
            )
            if rc.returncode == 0 and "SSH_READY" in rc.stdout:
                info = {"id": args.pod_id, "host": host, "port": int(port), "user": user, "pod": pod}
                if args.state_file:
                    pathlib.Path(args.state_file).write_text(json.dumps(info, indent=2))
                print(f"READY: {user}@{host}:{port}", flush=True)
                return
            print(f"  SSH not ready yet: rc={rc.returncode} err={rc.stderr.strip()[:120]}", flush=True)
        time.sleep(5)
    print("Timed out waiting for pod SSH", file=sys.stderr)
    sys.exit(1)


def cmd_status(key, args):
    path = f"/pods/{args.pod_id}" if args.pod_id else "/pods"
    code, resp = rest_call(key, "GET", path)
    print(f"HTTP {code}")
    print(json.dumps(resp, indent=2) if isinstance(resp, (dict, list)) else resp)


def cmd_delete(key, args):
    code, resp = rest_call(key, "DELETE", f"/pods/{args.pod_id}")
    print(f"DELETE /pods/{args.pod_id} -> HTTP {code}", flush=True)
    if code not in (200, 202, 204):
        print(resp, file=sys.stderr)
        sys.exit(1)
    time.sleep(2)
    _, r2 = rest_call(key, "GET", "/pods")
    pods = r2 if isinstance(r2, list) else (r2 or {}).get("pods", [])
    remaining = [p["id"] for p in pods if p.get("id") == args.pod_id]
    print(f"Verified remaining matching pods: {remaining}", flush=True)
    if remaining:
        sys.exit(2)


def cmd_verify_zero(key, args):
    code, resp = rest_call(key, "GET", "/pods")
    if code != 200:
        print(f"GET /pods failed ({code}): {resp}", file=sys.stderr)
        sys.exit(1)
    pods = resp if isinstance(resp, list) else (resp or {}).get("pods", [])
    if args.prefix:
        pods = [p for p in pods if (p.get("name") or "").startswith(args.prefix)]
    ids = [(p.get("id"), p.get("name"), p.get("status")) for p in pods]
    print(f"Matching active pods (prefix={args.prefix!r}): {ids}")
    if ids:
        sys.exit(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key-file", default="", help="Optional key file (defaults to RUNPOD_API_KEY env var)")
    sub = p.add_subparsers(dest="cmd", required=True)

    inv = sub.add_parser("inventory")
    inv.add_argument("--min-vram", type=int, default=1)
    inv.add_argument("--max-vram", type=int, default=96)
    inv.add_argument("--all", action="store_true")
    inv.add_argument("--json", action="store_true")

    c = sub.add_parser("create")
    c.add_argument("--name", default="mistral5-nano-bench")
    c.add_argument("--gpu-id", required=True)
    c.add_argument("--gpu-count", type=int, default=1)
    c.add_argument("--cloud", choices=["COMMUNITY", "SECURE"], default=None)
    c.add_argument("--image", default=DEFAULT_IMAGE)
    c.add_argument("--min-cuda", default="12.8")
    c.add_argument("--min-ram", type=int, default=64)
    c.add_argument("--min-vcpu", type=int, default=8)
    c.add_argument("--disk", type=int, default=180)
    c.add_argument("--pubkey", default="~/.ssh/id_ed25519.pub")
    c.add_argument("--state-file", default=None)

    w = sub.add_parser("wait")
    w.add_argument("pod_id")
    w.add_argument("--privkey", default="~/.ssh/id_ed25519")
    w.add_argument("--timeout", type=int, default=600)
    w.add_argument("--state-file", default=None)

    s = sub.add_parser("status")
    s.add_argument("pod_id", nargs="?")

    d = sub.add_parser("delete")
    d.add_argument("pod_id")

    vz = sub.add_parser("verify-zero")
    vz.add_argument("--prefix", default="", help="Only verify pods matching this name prefix")

    args = p.parse_args()
    key = pathlib.Path(args.key_file).read_text().strip() if args.key_file else os.environ.get("RUNPOD_API_KEY", "").strip()
    {
        "inventory": cmd_inventory,
        "create": cmd_create,
        "wait": cmd_wait,
        "status": cmd_status,
        "delete": cmd_delete,
        "verify-zero": cmd_verify_zero,
    }[args.cmd](key, args)


if __name__ == "__main__":
    main()
