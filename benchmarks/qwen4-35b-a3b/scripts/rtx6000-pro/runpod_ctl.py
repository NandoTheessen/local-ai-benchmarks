#!/usr/bin/env python3
"""
RunPod REST API v2 lifecycle helper for the Qwen4 RTX PRO 6000 benchmark pod.
Reads API key from --key-file (never prints or logs it).
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE = "https://api.runpod.io/v2"
GPU_ID = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"


def api_call(key, method, path, body=None):
    url = BASE + path
    headers = {
        "Authorization": f"Bearer {key}",
        "User-Agent": "curl/8.0",
    }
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
        err_body = e.read().decode(errors="replace")
        return e.code, err_body


def cmd_create(key, args):
    pubkey = pathlib.Path(args.pubkey).expanduser().read_text().strip()
    clouds = [args.cloud] if args.cloud else ["COMMUNITY", "SECURE"]
    for cloud in clouds:
        payload = {
            "name": args.name,
            "image": IMAGE,
            "cloud": cloud,
            "gpu": {
                "id": args.gpu_id,
                "count": 1,
                "minCudaVersion": "12.8",
                "minRamPerGpu": 48,
                "minVcpuCountPerGpu": 8,
            },
            "disk": args.disk,
            "ports": ["22/tcp"],
            "startSsh": True,
            "env": {
                "PUBLIC_KEY": pubkey,
            },
        }
        code, resp = api_call(key, "POST", "/pods", payload)
        if code in (200, 201):
            pod_id = resp["id"]
            print(f"Created pod {pod_id} on {cloud} ({args.gpu_id})", flush=True)
            if args.state_file:
                pathlib.Path(args.state_file).write_text(json.dumps(resp, indent=2))
            return
        print(f"Create on {cloud} failed ({code}): {resp}", file=sys.stderr, flush=True)
    sys.exit(1)


def cmd_wait(key, args):
    t0 = time.time()
    while time.time() - t0 < args.timeout:
        code, pod = api_call(key, "GET", f"/pods/{args.pod_id}")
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
            # Verify SSH actually accepts a command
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
            else:
                print(f"  SSH not ready yet: rc={rc.returncode} err={rc.stderr.strip()[:120]}", flush=True)
        time.sleep(5)
    print("Timed out waiting for pod SSH", file=sys.stderr)
    sys.exit(1)


def cmd_status(key, args):
    path = f"/pods/{args.pod_id}" if args.pod_id else "/pods"
    code, resp = api_call(key, "GET", path)
    print(f"HTTP {code}")
    print(json.dumps(resp, indent=2) if isinstance(resp, (dict, list)) else resp)


def cmd_delete(key, args):
    code, resp = api_call(key, "DELETE", f"/pods/{args.pod_id}")
    print(f"DELETE /pods/{args.pod_id} -> HTTP {code}", flush=True)
    if code not in (200, 202, 204):
        print(resp, file=sys.stderr)
        sys.exit(1)
    # Confirm pod is gone
    time.sleep(2)
    c2, r2 = api_call(key, "GET", "/pods")
    remaining = [p["id"] for p in (r2 or {}).get("pods", []) if p.get("id") == args.pod_id]
    print(f"Verified remaining matching pods: {remaining}", flush=True)
    if remaining:
        sys.exit(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key-file", required=True)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create")
    c.add_argument("--name", default="qwen4-rtx6000-bench")
    c.add_argument("--gpu-id", default=GPU_ID)
    c.add_argument("--cloud", choices=["COMMUNITY", "SECURE"], default=None)
    c.add_argument("--disk", type=int, default=120)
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

    args = p.parse_args()
    key = pathlib.Path(args.key_file).read_text().strip()
    {"create": cmd_create, "wait": cmd_wait, "status": cmd_status, "delete": cmd_delete}[args.cmd](key, args)


if __name__ == "__main__":
    main()
