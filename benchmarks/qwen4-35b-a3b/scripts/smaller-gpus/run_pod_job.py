#!/usr/bin/env python3
"""
Fault-tolerant end-to-end RunPod job runner:
  1. Creates pod (tries candidate GPU IDs across COMMUNITY -> SECURE)
  2. Waits for direct SSH
  3. Uploads scripts via scp
  4. Runs remote command via ssh
  5. Downloads artifact tarball & extracts locally
  6. FINALLY: ALWAYS deletes the pod & confirms termination!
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
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
SSH_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=10",
]


def api_call(key, method, path, body=None):
    url = BASE + path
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


def create_pod(key, name, gpu_ids, disk, min_ram, min_vcpu, pubkey, clouds):
    for gid in gpu_ids:
        for cloud in clouds:
            payload = {
                "name": name,
                "image": IMAGE,
                "cloud": cloud,
                "gpu": {
                    "id": gid,
                    "count": 1,
                    "minCudaVersion": "12.8",
                    "minRamPerGpu": min_ram,
                    "minVcpuCountPerGpu": min_vcpu,
                },
                "disk": disk,
                "ports": ["22/tcp"],
                "startSsh": True,
                "env": {"PUBLIC_KEY": pubkey},
            }
            code, resp = api_call(key, "POST", "/pods", payload)
            if code in (200, 201):
                print(f"[{name}] Created pod {resp['id']} on {cloud} ({gid}, disk={disk}GB)", flush=True)
                return resp["id"], cloud, gid
            print(f"[{name}] Create {gid} on {cloud} failed ({code}): {str(resp)[:200]}", flush=True)
    raise RuntimeError(f"[{name}] Could not create pod for any of {gpu_ids} on {clouds}")


def wait_ssh(key, name, pod_id, privkey, timeout=480):
    t0 = time.time()
    while time.time() - t0 < timeout:
        code, pod = api_call(key, "GET", f"/pods/{pod_id}")
        if code == 200:
            status = pod.get("status") or pod.get("desiredStatus")
            direct = (pod.get("ssh") or {}).get("direct")
            if status == "RUNNING" and direct and direct.get("host") and direct.get("port"):
                host = direct["host"]
                port = str(direct["port"])
                user = direct.get("username", "root")
                rc = subprocess.run(
                    ["ssh", "-i", privkey, *SSH_OPTS, "-o", "ConnectTimeout=8", "-o", "BatchMode=yes", "-p", port, f"{user}@{host}", "echo SSH_OK"],
                    capture_output=True, text=True,
                )
                if rc.returncode == 0 and "SSH_OK" in rc.stdout:
                    print(f"[{name}] SSH ready in {time.time()-t0:.1f}s -> {user}@{host}:{port}", flush=True)
                    return user, host, port
        time.sleep(5)
    raise RuntimeError(f"[{name}] Timed out waiting for SSH on pod {pod_id}")


def delete_pod(key, name, pod_id):
    for attempt in range(3):
        code, resp = api_call(key, "DELETE", f"/pods/{pod_id}")
        print(f"[{name}] DELETE /pods/{pod_id} -> HTTP {code}", flush=True)
        if code in (200, 202, 204, 404):
            return
        time.sleep(3)
    print(f"[{name}] WARNING: delete may have failed for {pod_id}: {resp}", file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key-file", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--gpu-id", action="append", required=True)
    p.add_argument("--cloud", action="append", default=None)
    p.add_argument("--disk", type=int, default=120)
    p.add_argument("--min-ram", type=int, default=32)
    p.add_argument("--min-vcpu", type=int, default=4)
    p.add_argument("--remote-dir", required=True)
    p.add_argument("--upload", action="append", required=True)
    p.add_argument("--remote-cmd", required=True)
    p.add_argument("--remote-artifact", required=True)
    p.add_argument("--local-dest", required=True)
    p.add_argument("--pubkey", default="~/.ssh/id_ed25519.pub")
    p.add_argument("--privkey", default="~/.ssh/id_ed25519")
    args = p.parse_args()

    key = pathlib.Path(args.key_file).read_text().strip()
    pubkey = pathlib.Path(args.pubkey).expanduser().read_text().strip()
    privkey = str(pathlib.Path(args.privkey).expanduser())
    clouds = args.cloud or ["COMMUNITY", "SECURE"]
    dest = pathlib.Path(args.local_dest)
    dest.mkdir(parents=True, exist_ok=True)

    pod_id = None
    t_pod_start = time.time()
    try:
        pod_id, cloud, gid = create_pod(key, args.name, args.gpu_id, args.disk, args.min_ram, args.min_vcpu, pubkey, clouds)
        t_pod_start = time.time()
        user, host, port = wait_ssh(key, args.name, pod_id, privkey)

        # Upload scripts
        subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", f"mkdir -p {args.remote_dir}"], check=True)
        subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", port, *args.upload, f"{user}@{host}:{args.remote_dir}/"], check=True)
        subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", f"chmod +x {args.remote_dir}/*.sh {args.remote_dir}/*.py 2>/dev/null || true"], check=True)

        # Run remote benchmark
        print(f"[{args.name}] Running remote command...", flush=True)
        rc = subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", args.remote_cmd])
        print(f"[{args.name}] Remote command exited {rc.returncode}", flush=True)

        # Download artifacts even if partial (if tarball exists), else pack whatever results exist
        local_tar = dest / pathlib.Path(args.remote_artifact).name
        dl = subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", port, f"{user}@{host}:{args.remote_artifact}", str(local_tar)])
        if dl.returncode != 0:
            # Fallback: pack any logs/results that were produced
            fallback = f"tar --exclude=models --exclude=llama.cpp --exclude='*.kld' -czf /tmp/partial.tar.gz -C {pathlib.Path(args.remote_dir).parent} results logs scripts 2>/dev/null || true"
            subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", fallback])
            subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", port, f"{user}@{host}:/tmp/partial.tar.gz", str(dest / "partial.tar.gz")])
        else:
            raw_dir = dest / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(raw_dir)], check=True)
            (dest / "run_meta.json").write_text(json.dumps({
                "name": args.name,
                "pod_id": pod_id,
                "cloud": cloud,
                "gpu_id": gid,
                "billable_s": round(time.time() - t_pod_start, 1),
                "exit_code": rc.returncode,
            }, indent=2))
            print(f"[{args.name}] Downloaded & extracted to {raw_dir} (billable ~{(time.time()-t_pod_start)/60:.1f} min)", flush=True)
        if rc.returncode != 0:
            sys.exit(rc.returncode)
    finally:
        if pod_id:
            delete_pod(key, args.name, pod_id)


if __name__ == "__main__":
    main()
