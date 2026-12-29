#!/usr/bin/env python3
"""
Fault-tolerant end-to-end RunPod v2 job runner for Strata & llama.cpp benchmarks.
Features:
  - Optional retry window (--retry-seconds) for scarce GPUs (e.g. 8 GB / 12 GB) before failing/falling back
  - Automatic transport selection: direct SSH when available, /v2/pods/{id}/exec fallback for CGNAT pods
  - Uploads scripts, launches remote job, streams progress, downloads artifact tarball
  - GUARANTEED pod deletion in finally + post-delete verification (never touches other pods)
"""
import argparse
import base64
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


def api_call(key, method, path, body=None, timeout=45):
    url = BASE + path
    headers = {"Authorization": f"Bearer {key}", "User-Agent": "curl/8.0"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def create_pod_with_retry(key, name, gpu_ids, disk, min_ram, min_vcpu, pubkey, clouds, image, retry_seconds, min_cuda="12.4", retry_interval=20):
    deadline = time.time() + max(0, retry_seconds)
    attempt = 0
    while True:
        attempt += 1
        for gid in gpu_ids:
            for cloud in clouds:
                gpu_spec = {
                    "id": gid,
                    "count": 1,
                }
                if min_cuda:
                    gpu_spec["minCudaVersion"] = min_cuda
                if min_ram and min_ram > 0:
                    gpu_spec["minRamPerGpu"] = min_ram
                if min_vcpu and min_vcpu > 0:
                    gpu_spec["minVcpuCountPerGpu"] = min_vcpu
                payload = {
                    "name": name,
                    "image": image,
                    "cloud": cloud,
                    "gpu": gpu_spec,
                    "disk": disk,
                    "ports": ["22/tcp"],
                    "startSsh": True,
                    "env": {"PUBLIC_KEY": pubkey},
                }
                code, resp = api_call(key, "POST", "/pods", payload)
                if code in (200, 201):
                    print(f"[{name}] Created pod {resp['id']} on {cloud} ({gid}, disk={disk}GB, attempt={attempt})", flush=True)
                    return resp["id"], cloud, gid
                msg = str(resp).replace("\n", " ")[:180]
                if attempt == 1 or attempt % 3 == 0:
                    print(f"[{name}] Attempt {attempt}: {gid} on {cloud} failed ({code}): {msg}", flush=True)
        if time.time() >= deadline:
            raise RuntimeError(f"[{name}] Could not create pod for {gpu_ids} on {clouds} after {attempt} attempts ({retry_seconds}s)")
        rem = int(deadline - time.time())
        print(f"[{name}] No stock yet; retrying in {min(retry_interval, max(1, rem))}s ({rem}s remaining)...", flush=True)
        time.sleep(min(retry_interval, max(1, rem)))


def pod_exec(key, pod_id, cmd_list, timeout_s=25):
    body = {"command": cmd_list, "timeoutSeconds": timeout_s}
    code, resp = api_call(key, "POST", f"/pods/{pod_id}/exec", body, timeout=timeout_s + 20)
    if code != 200:
        raise RuntimeError(f"exec HTTP {code}: {str(resp)[:250]}")
    return resp


def wait_ready(key, name, pod_id, privkey, timeout=420):
    """Wait until pod is RUNNING and either direct SSH or /exec responds."""
    t0 = time.time()
    running_since = None
    while time.time() - t0 < timeout:
        code, pod = api_call(key, "GET", f"/pods/{pod_id}")
        if code == 200:
            status = pod.get("status") or pod.get("desiredStatus")
            direct = (pod.get("ssh") or {}).get("direct")
            if status == "RUNNING":
                if running_since is None:
                    running_since = time.time()
                if direct and direct.get("host") and direct.get("port"):
                    host = direct["host"]
                    port = str(direct["port"])
                    user = direct.get("username", "root")
                    rc = subprocess.run(
                        [
                            "ssh", "-i", privkey, *SSH_OPTS,
                            "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
                            "-p", port, f"{user}@{host}", "echo SSH_OK",
                        ],
                        capture_output=True, text=True,
                    )
                    if rc.returncode == 0 and "SSH_OK" in rc.stdout:
                        print(f"[{name}] Direct SSH ready in {time.time()-t0:.1f}s -> {user}@{host}:{port}", flush=True)
                        return ("ssh", user, host, port)
                # After 35s of RUNNING without direct SSH, try /exec transport (CGNAT pod)
                if time.time() - running_since >= 35:
                    try:
                        r = pod_exec(key, pod_id, ["bash", "-lc", "echo EXEC_OK"], timeout_s=12)
                        if r.get("exitCode") == 0 and "EXEC_OK" in (r.get("stdout") or ""):
                            print(f"[{name}] /exec transport ready in {time.time()-t0:.1f}s (no direct SSH)", flush=True)
                            return ("exec", None, None, None)
                    except Exception:
                        pass
        time.sleep(5)
    raise RuntimeError(f"[{name}] Timed out waiting for SSH or /exec on pod {pod_id}")


def delete_pod(key, name, pod_id):
    for attempt in range(4):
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


def run_via_exec(key, name, pod_id, remote_dir, uploads, remote_cmd, remote_artifact, dest):
    # Upload scripts as base64 chunks
    pod_exec(key, pod_id, ["bash", "-lc", f"mkdir -p {remote_dir}"], timeout_s=15)
    for up in uploads:
        p = pathlib.Path(up)
        b64 = base64.b64encode(p.read_bytes()).decode()
        dst = f"{remote_dir}/{p.name}"
        pod_exec(key, pod_id, ["bash", "-lc", f"rm -f {dst}.b64"], timeout_s=10)
        chunk = 3000
        for i in range(0, len(b64), chunk):
            part = b64[i:i + chunk]
            pod_exec(key, pod_id, ["bash", "-lc", f"printf '%s' '{part}' >> {dst}.b64"], timeout_s=15)
        pod_exec(key, pod_id, ["bash", "-lc", f"base64 -d {dst}.b64 > {dst} && rm -f {dst}.b64 && chmod +x {dst}"], timeout_s=15)
    print(f"[{name}] Uploaded {len(uploads)} files via /exec", flush=True)

    # Launch detached runner
    logf = f"{remote_dir}/_job_stdout.log"
    rcf = f"{remote_dir}/_job_exit.code"
    wrapper = f"nohup bash -lc '({remote_cmd}) > {logf} 2>&1; echo $? > {rcf}' >/dev/null 2>&1 &"
    pod_exec(key, pod_id, ["bash", "-lc", wrapper], timeout_s=15)
    print(f"[{name}] Launched detached remote job via /exec", flush=True)

    last_lines = 0
    while True:
        time.sleep(20)
        r = pod_exec(
            key, pod_id,
            ["bash", "-lc", f"wc -l < {logf} 2>/dev/null || echo 0; echo ---RC---; cat {rcf} 2>/dev/null || echo RUNNING; echo ---TAIL---; tail -n 12 {logf} 2>/dev/null || true"],
            timeout_s=20,
        )
        out = r.get("stdout") or ""
        try:
            head, rest = out.split("---RC---\n", 1)
            rc_str, tail = rest.split("---TAIL---\n", 1)
            nlines = int(head.strip() or 0)
            rc_str = rc_str.strip()
        except Exception:
            nlines, rc_str, tail = last_lines, "RUNNING", out[-400:]
        if nlines != last_lines:
            last_lines = nlines
            for line in tail.strip().splitlines()[-6:]:
                print(f"[{name}] {line}", flush=True)
        if rc_str != "RUNNING":
            exit_code = int(rc_str) if rc_str.isdigit() else 1
            print(f"[{name}] Remote /exec job finished with exit={exit_code}", flush=True)
            break

    # Download artifact via base64 chunks
    chk = pod_exec(key, pod_id, ["bash", "-lc", f"test -f {remote_artifact} && wc -c < {remote_artifact} || echo MISSING"], timeout_s=15)
    sz_str = (chk.get("stdout") or "").strip()
    target_remote = remote_artifact
    if sz_str == "MISSING":
        parent = str(pathlib.Path(remote_dir).parent)
        pod_exec(key, pod_id, ["bash", "-lc", f"tar --exclude=models --exclude=llama.cpp --exclude='*.gguf' --exclude='*.strata' -czf /tmp/partial.tar.gz -C {parent} results logs scripts 2>/dev/null || true"], timeout_s=25)
        target_remote = "/tmp/partial.tar.gz"
        chk = pod_exec(key, pod_id, ["bash", "-lc", f"wc -c < {target_remote}"], timeout_s=15)
        sz_str = (chk.get("stdout") or "").strip()
    total_bytes = int(sz_str)
    local_tar = dest / pathlib.Path(target_remote).name
    print(f"[{name}] Pulling {target_remote} ({total_bytes:,} bytes) via /exec...", flush=True)
    # Base64 slice pull (36KB raw -> ~48KB b64 per call)
    step = 36000
    raw_chunks = []
    for off in range(0, total_bytes, step):
        r = pod_exec(
            key, pod_id,
            ["bash", "-lc", f"dd if={target_remote} bs=1 skip={off} count={step} 2>/dev/null | base64 -w0"],
            timeout_s=25,
        )
        raw_chunks.append(base64.b64decode((r.get("stdout") or "").strip()))
    local_tar.write_bytes(b"".join(raw_chunks))
    return exit_code, local_tar


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key-file", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--gpu-id", action="append", required=True)
    p.add_argument("--cloud", action="append", default=None)
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--disk", type=int, default=140)
    p.add_argument("--min-ram", type=int, default=48)
    p.add_argument("--min-vcpu", type=int, default=8)
    p.add_argument("--min-cuda", default="12.4")
    p.add_argument("--retry-seconds", type=int, default=0)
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
        pod_id, cloud, gid = create_pod_with_retry(
            key, args.name, args.gpu_id, args.disk, args.min_ram, args.min_vcpu,
            pubkey, clouds, args.image, args.retry_seconds, min_cuda=args.min_cuda,
        )
        t_pod_start = time.time()
        transport, user, host, port = wait_ready(key, args.name, pod_id, privkey)

        if transport == "ssh":
            subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", f"mkdir -p {args.remote_dir}"], check=True)
            subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", port, *args.upload, f"{user}@{host}:{args.remote_dir}/"], check=True)
            subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", f"chmod +x {args.remote_dir}/*.sh {args.remote_dir}/*.py 2>/dev/null || true"], check=True)
            print(f"[{args.name}] Running remote command via SSH...", flush=True)
            rc = subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", args.remote_cmd])
            exit_code = rc.returncode
            print(f"[{args.name}] Remote command exited {exit_code}", flush=True)

            local_tar = dest / pathlib.Path(args.remote_artifact).name
            dl = subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", port, f"{user}@{host}:{args.remote_artifact}", str(local_tar)])
            if dl.returncode != 0:
                parent = str(pathlib.Path(args.remote_dir).parent)
                fallback = f"tar --exclude=models --exclude=llama.cpp --exclude='*.gguf' --exclude='*.strata' -czf /tmp/partial.tar.gz -C {parent} results logs scripts 2>/dev/null || true"
                subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", fallback])
                local_tar = dest / "partial.tar.gz"
                subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", port, f"{user}@{host}:/tmp/partial.tar.gz", str(local_tar)])
        else:
            exit_code, local_tar = run_via_exec(
                key, args.name, pod_id, args.remote_dir, args.upload, args.remote_cmd, args.remote_artifact, dest
            )

        if local_tar.exists() and local_tar.stat().st_size > 0:
            raw_dir = dest / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(raw_dir)], check=True)
            (dest / "run_meta.json").write_text(json.dumps({
                "name": args.name,
                "pod_id": pod_id,
                "cloud": cloud,
                "gpu_id": gid,
                "transport": transport,
                "billable_s": round(time.time() - t_pod_start, 1),
                "exit_code": exit_code,
            }, indent=2))
            print(f"[{args.name}] Extracted artifacts to {raw_dir} (billable ~{(time.time()-t_pod_start)/60:.1f} min)", flush=True)
        if exit_code != 0:
            sys.exit(exit_code)
    finally:
        if pod_id:
            delete_pod(key, args.name, pod_id)


if __name__ == "__main__":
    main()
