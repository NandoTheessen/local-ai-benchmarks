#!/usr/bin/env python3
"""
Re-attach to an already-running RunPod benchmark pod after a local restart:
  1. Polls SSH until the remote script exits / artifact tarball appears
  2. Downloads & extracts the artifact tarball
  3. GUARANTEES DELETE /v2/pods/{pod_id} in finally + post-delete verification!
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
SSH_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=6",
    "-o", "ConnectTimeout=10",
]


def api_call(key, method, path):
    req = urllib.request.Request(BASE + path, headers={"Authorization": f"Bearer {key}", "User-Agent": "curl/8.0"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def delete_pod(key, name, pod_id):
    for _ in range(4):
        code, resp = api_call(key, "DELETE", f"/pods/{pod_id}")
        print(f"[{name}] DELETE /pods/{pod_id} -> HTTP {code}", flush=True)
        if code in (200, 202, 204, 404):
            time.sleep(2)
            c2, r2 = api_call(key, "GET", "/pods")
            if c2 == 200:
                pods = r2.get("pods", []) if isinstance(r2, dict) else (r2 or [])
                still = [p.get("id") for p in pods if p.get("id") == pod_id]
                print(f"[{name}] Post-delete verification: pod_still_present={bool(still)}, total_active_pods={len(pods)}", flush=True)
            return
        time.sleep(3)
    print(f"[{name}] WARNING: delete may have failed for {pod_id}: {resp}", file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key-file", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--pod-id", required=True)
    p.add_argument("--gpu-id", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--port", required=True)
    p.add_argument("--watch-pattern", required=True)
    p.add_argument("--remote-log", required=True)
    p.add_argument("--remote-artifact", required=True)
    p.add_argument("--local-dest", required=True)
    p.add_argument("--privkey", default="~/.ssh/id_ed25519")
    args = p.parse_args()

    key = pathlib.Path(args.key_file).read_text().strip()
    privkey = str(pathlib.Path(args.privkey).expanduser())
    dest = pathlib.Path(args.local_dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = f"root@{args.host}"

    try:
        last_tail = ""
        pat = f"[{args.watch_pattern[0]}]{args.watch_pattern[1:]}" if args.watch_pattern else ""
        while True:
            cmd = (
                f"ALIVE=$(pgrep -f '{pat}' | wc -l); "
                f"HAS_TAR=$(test -f '{args.remote_artifact}' && echo 1 || echo 0); "
                f"echo ALIVE=$ALIVE HAS_TAR=$HAS_TAR; "
                f"tail -n 6 '{args.remote_log}' 2>/dev/null || true"
            )
            rc = subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", str(args.port), target, cmd], capture_output=True, text=True)
            out = rc.stdout.strip()
            lines = out.splitlines()
            hdr = lines[0] if lines else ""
            tail = "\n".join(lines[1:])
            if tail and tail != last_tail:
                last_tail = tail
                for l in lines[1:]:
                    print(f"[{args.name}] {l}", flush=True)
            if "HAS_TAR=1" in hdr or ("ALIVE=0" in hdr and rc.returncode == 0):
                print(f"[{args.name}] Remote job finished ({hdr})", flush=True)
                break
            time.sleep(30)

        local_tar = dest / pathlib.Path(args.remote_artifact).name
        dl = subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", str(args.port), f"{target}:{args.remote_artifact}", str(local_tar)])
        if dl.returncode != 0:
            print(f"[{args.name}] Main tarball missing; packing partial results...", flush=True)
            subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", str(args.port), target,
                            "tar --exclude=models --exclude=llama.cpp --exclude='*.gguf' --exclude='*.strata' -czf /tmp/partial.tar.gz -C /root/strata_bench results logs scripts 2>/dev/null || true"])
            local_tar = dest / "partial.tar.gz"
            subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", str(args.port), f"{target}:/tmp/partial.tar.gz", str(local_tar)])

        if local_tar.exists() and local_tar.stat().st_size > 0:
            raw_dir = dest / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(raw_dir)], check=True)
            (dest / "run_meta.json").write_text(json.dumps({
                "name": args.name,
                "pod_id": args.pod_id,
                "cloud": "SECURE",
                "gpu_id": args.gpu_id,
                "transport": "ssh-reattached",
                "exit_code": 0 if dl.returncode == 0 else 1,
            }, indent=2))
            print(f"[{args.name}] Extracted artifacts to {raw_dir}", flush=True)
    finally:
        delete_pod(key, args.name, args.pod_id)


if __name__ == "__main__":
    main()
