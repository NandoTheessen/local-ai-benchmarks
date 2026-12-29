#!/usr/bin/env python3
"""Wait for an already-running RunPod benchmark pod to finish, harvest artifacts, update status.json, and guarantee DELETE /pods/{id}."""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE = "https://api.runpod.io/v2"
ROOT = pathlib.Path(__file__).resolve().parent.parent
SSH_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=6",
]


def api_call(key, method, path, timeout=45):
    req = urllib.request.Request(
        BASE + path,
        headers={"Authorization": f"Bearer {key}", "User-Agent": "curl/8.0"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def delete_pod(key, pod_id):
    for attempt in range(1, 6):
        code, body = api_call(key, "DELETE", f"/pods/{pod_id}")
        print(f"[harvest:{pod_id}] DELETE -> HTTP {code}", flush=True)
        if code in (200, 202, 204, 404):
            break
        time.sleep(5 * attempt)


def ssh_run(privkey, host, port, cmd, timeout=60):
    return subprocess.run(
        ["ssh", "-i", privkey, *SSH_OPTS, "-p", str(port), f"root@{host}", cmd],
        capture_output=True, text=True, timeout=timeout,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tier", required=True)
    p.add_argument("--pod-id", required=True)
    p.add_argument("--privkey", default="~/.ssh/id_ed25519")
    p.add_argument("--poll-s", type=int, default=30)
    args = p.parse_args()

    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("RUNPOD_API_KEY missing")
    privkey = str(pathlib.Path(args.privkey).expanduser())
    out_dir = ROOT / "results" / args.tier
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"

    code, det = api_call(key, "GET", f"/pods/{args.pod_id}")
    if code != 200:
        raise RuntimeError(f"Pod {args.pod_id} GET failed: {code} {det}")
    direct = (det.get("ssh") or {}).get("direct")
    if not direct or not direct.get("host"):
        raise RuntimeError(f"Pod {args.pod_id} has no direct SSH: {direct}")
    host, port = direct["host"], direct["port"]
    gpu_id = (det.get("gpu") or {}).get("id", "unknown")
    cost = det.get("cost")
    cloud = det.get("cloud", "UNKNOWN")
    created_at = det.get("createdAt", "")

    st = {
        "tier": args.tier,
        "status": "running",
        "pid": os.getpid(),
        "pod_id": args.pod_id,
        "gpu": gpu_id,
        "cloud": cloud,
        "price": cost,
        "started_at": created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    status_path.write_text(json.dumps(st, indent=2))
    print(f"[harvest:{args.tier}] Attached to live pod {args.pod_id} ({gpu_id}, ${cost}/hr) @ {host}:{port}", flush=True)

    rc = 1
    remote_done = False
    try:
        t0 = time.time()
        while True:
            r = ssh_run(
                privkey, host, port,
                "pgrep -f '[r]un_tier_pod.py' >/dev/null && echo RUNNING || echo DONE; "
                "ls -1 /root/glimmerbench/results/speed-*.jsonl /root/glimmerbench/results/quality/quality-*-summary.json 2>/dev/null | wc -l",
                timeout=30,
            )
            lines = [l.strip() for l in r.stdout.splitlines() if l.strip()]
            state = lines[0] if lines else "UNKNOWN"
            nfiles = lines[1] if len(lines) > 1 else "?"
            print(f"[harvest:{args.tier}] t+{int(time.time()-t0)}s state={state} artifacts={nfiles}", flush=True)
            if state == "DONE":
                remote_done = True
                break
            time.sleep(args.poll_s)

        # Ensure tarball exists and pull everything cleanly
        ssh_run(
            privkey, host, port,
            "test -s /root/glimmerbench/artifacts.tar.gz || tar -czf /root/glimmerbench/artifacts.tar.gz -C /root/glimmerbench results logs",
            timeout=180,
        )
        local_tar = out_dir / "artifacts.tar.gz"
        scp = subprocess.run(
            ["scp", "-i", privkey, *SSH_OPTS, "-P", str(port), f"root@{host}:/root/glimmerbench/artifacts.tar.gz", str(local_tar)],
            check=True,
        )
        raw_dir = out_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(raw_dir)], check=True)

        # Compute approx billable duration from createdAt
        billable_s = None
        if created_at:
            try:
                import datetime
                dt0 = datetime.datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                billable_s = round((datetime.datetime.now(datetime.timezone.utc) - dt0).total_seconds(), 1)
            except Exception:
                pass
        (out_dir / "run_meta.json").write_text(json.dumps({
            "name": f"glimmer15-{args.tier}",
            "pod_id": args.pod_id,
            "cloud": cloud,
            "gpu_id": gpu_id,
            "cost_per_hr": cost,
            "transport": "ssh-harvest",
            "billable_s": billable_s,
            "exit_code": 0,
        }, indent=2))
        rc = 0
        print(f"[harvest:{args.tier}] Extracted to {raw_dir} (billable ~{(billable_s or 0)/60:.1f} min)", flush=True)
    finally:
        if remote_done:
            delete_pod(key, args.pod_id)
            st["status"] = "done" if rc == 0 else "failed"
            st["rc"] = rc
            st["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            status_path.write_text(json.dumps(st, indent=2))
            print(f"[harvest:{args.tier}] COMPLETE status={st['status']}", flush=True)
        else:
            print(f"[harvest:{args.tier}] Harvester interrupted before remote completion; pod {args.pod_id} kept alive for re-attach.", flush=True)


if __name__ == "__main__":
    main()
