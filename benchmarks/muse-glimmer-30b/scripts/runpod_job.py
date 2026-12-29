#!/usr/bin/env python3
"""
Fault-tolerant end-to-end RunPod v2 job runner for Mistral 5 Nano benchmarks.
Battle-tested pattern from Qwen4 Strata benchmarks:
  - Retries scarce GPUs (--retry-seconds) across multiple fallback GPU IDs / clouds
  - Automatic transport: direct SSH when available, /v2/pods/{id}/exec fallback for CGNAT pods
  - Uploads scripts, launches detached/SSH job, streams progress, downloads artifact tarball
  - GUARANTEED pod deletion in finally: (only deletes the pod THIS invocation created)
"""
import argparse
import base64
import json
import os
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


def create_pod_with_retry(key, name, gpu_ids, disk, min_ram, min_vcpu, pubkey, clouds, image, retry_seconds, min_cuda="12.8", retry_interval=20):
    deadline = time.time() + max(0, retry_seconds)
    attempt = 0
    while True:
        attempt += 1
        for gid in gpu_ids:
            for cloud in clouds:
                gpu_spec = {"id": gid, "count": 1}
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
                    cost = resp.get("cost")
                    mem = (resp.get("gpu") or {}).get("memory")
                    vcpu = (resp.get("gpu") or {}).get("vcpuCount")
                    print(
                        f"[{name}] Created pod {resp['id']} on {cloud} ({gid}, ${cost}/hr, "
                        f"RAM={mem}GB, vCPU={vcpu}, disk={disk}GB, attempt={attempt})",
                        flush=True,
                    )
                    return resp["id"], cloud, gid, resp
                msg = str(resp).replace("\n", " ")[:180]
                if attempt == 1 or attempt % 3 == 0:
                    print(f"[{name}] Attempt {attempt}: {gid} on {cloud} failed ({code}): {msg}", flush=True)
        if time.time() >= deadline:
            raise RuntimeError(f"[{name}] Could not create pod for {gpu_ids} on {clouds} after {attempt} attempts")
        rem = int(deadline - time.time())
        time.sleep(min(retry_interval, max(1, rem)))


def pod_exec(key, pod_id, cmd_list, timeout_s=25):
    body = {"command": cmd_list, "timeoutSeconds": timeout_s}
    code, resp = api_call(key, "POST", f"/pods/{pod_id}/exec", body, timeout=timeout_s + 20)
    if code != 200:
        raise RuntimeError(f"exec HTTP {code}: {str(resp)[:250]}")
    return resp


def wait_ready(key, name, pod_id, privkey, timeout=480):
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
                if time.time() - running_since >= 30:
                    try:
                        r = pod_exec(key, pod_id, ["bash", "-lc", "echo EXEC_OK"], timeout_s=12)
                        if r.get("exitCode") == 0 and "EXEC_OK" in (r.get("stdout") or ""):
                            print(f"[{name}] /exec transport ready in {time.time()-t0:.1f}s (CGNAT pod)", flush=True)
                            return ("exec", None, None, None)
                    except Exception:
                        pass
        time.sleep(5)
    raise RuntimeError(f"[{name}] Timed out waiting for SSH or /exec on pod {pod_id}")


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
                print(f"[{name}] Post-delete: still_present={bool(still)}, total_active_pods={len(pods)}", flush=True)
            return
        time.sleep(3)
    print(f"[{name}] WARNING: delete may have failed for {pod_id}: {resp}", file=sys.stderr, flush=True)


def run_via_exec(key, name, pod_id, remote_dir, uploads, remote_cmd, remote_artifact, dest):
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

    logf = f"{remote_dir}/_job_stdout.log"
    rcf = f"{remote_dir}/_job_exit.code"
    wrapper = f"nohup bash -lc '({remote_cmd}) > {logf} 2>&1; echo $? > {rcf}' >/dev/null 2>&1 &"
    pod_exec(key, pod_id, ["bash", "-lc", wrapper], timeout_s=15)
    print(f"[{name}] Launched detached remote job via /exec", flush=True)

    last_lines = 0
    while True:
        time.sleep(25)
        try:
            r = pod_exec(
                key, pod_id,
                ["bash", "-lc", f"wc -l < {logf} 2>/dev/null || echo 0; echo ---RC---; cat {rcf} 2>/dev/null || echo RUNNING; echo ---TAIL---; tail -n 12 {logf} 2>/dev/null || true"],
                timeout_s=20,
            )
        except Exception as e:
            print(f"[{name}] Transient poll error: {e}", flush=True)
            continue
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

    chk = pod_exec(key, pod_id, ["bash", "-lc", f"test -f {remote_artifact} && wc -c < {remote_artifact} || echo MISSING"], timeout_s=15)
    sz_str = (chk.get("stdout") or "").strip()
    target_remote = remote_artifact
    if sz_str == "MISSING":
        parent = str(pathlib.Path(remote_dir).parent)
        pod_exec(
            key, pod_id,
            ["bash", "-lc", f"tar --exclude=models --exclude=llama.cpp --exclude=ninfer --exclude=basalt --exclude='*.gguf' --exclude='*.strata' --exclude='*.ninfer' --exclude='*.basalt' -czf /tmp/partial.tar.gz -C {parent} results logs scripts 2>/dev/null || true"],
            timeout_s=25,
        )
        target_remote = "/tmp/partial.tar.gz"
        chk = pod_exec(key, pod_id, ["bash", "-lc", f"wc -c < {target_remote}"], timeout_s=15)
        sz_str = (chk.get("stdout") or "").strip()
    total_bytes = int(sz_str)
    local_tar = dest / pathlib.Path(target_remote).name
    print(f"[{name}] Pulling {target_remote} ({total_bytes:,} bytes) via /exec...", flush=True)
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


def check_pcie_and_cuda(key, name, pod_id, transport, user, host, port, privkey, min_pcie_gen, min_pcie_width):
    """Verify PCIe link gen/width and basic CUDA availability before investing setup time."""
    probe = (
        "nvidia-smi --query-gpu=name,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current "
        "--format=csv,noheader,nounits && "
        "python3 -c \"import torch; assert torch.cuda.is_available(), 'CUDA_UNAVAILABLE'; "
        "x=torch.empty(128*1024*1024,dtype=torch.uint8,pin_memory=True); y=torch.empty(128*1024*1024,dtype=torch.uint8,device='cuda'); "
        "import time; y.copy_(x); torch.cuda.synchronize(); t0=time.perf_counter(); "
        "[y.copy_(x) for _ in range(4)]; torch.cuda.synchronize(); "
        "print(f'H2D_GBPS={(4*128/1024.0)/(time.perf_counter()-t0):.1f}')\""
    )
    if transport == "ssh":
        rc = subprocess.run(
            ["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", probe],
            capture_output=True, text=True, timeout=45,
        )
        out = (rc.stdout or "") + "\n" + (rc.stderr or "")
        ok_rc = rc.returncode == 0
    else:
        r = pod_exec(key, pod_id, ["bash", "-lc", probe], timeout_s=35)
        out = (r.get("stdout") or "") + "\n" + (r.get("stderr") or "")
        ok_rc = r.get("exitCode") == 0

    lines = [l.strip() for l in out.splitlines() if l.strip()]
    print(f"[{name}] Hardware gate: {' | '.join(lines[:3])}", flush=True)
    if not ok_rc or "CUDA_UNAVAILABLE" in out or "H2D_GBPS=" not in out:
        return False, f"CUDA check failed: {out[-300:]}"

    parts = [p.strip() for p in lines[0].split(",")]
    try:
        gen_max = int(parts[1])
        width_max = int(parts[3])
        width_cur = int(parts[4])
    except Exception:
        return False, f"Could not parse nvidia-smi PCIe line: {lines[0]}"

    h2d = 0.0
    for l in lines:
        if l.startswith("H2D_GBPS="):
            h2d = float(l.split("=", 1)[1])

    # Require negotiated max link >= min_pcie_gen AND active width >= min_pcie_width (or measured H2D >= 18 GB/s for Gen4 x16)
    if min_pcie_gen and gen_max < min_pcie_gen:
        return False, f"PCIe Gen {gen_max} < required Gen {min_pcie_gen}"
    if min_pcie_width and width_cur < min_pcie_width and h2d < 18.0:
        return False, f"PCIe width x{width_cur} (max x{width_max}, H2D={h2d:.1f} GB/s) < required x{min_pcie_width}"
    return True, f"PCIe Gen{gen_max} x{width_cur} (H2D={h2d:.1f} GB/s) OK"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key-file", default="", help="Optional key file (defaults to RUNPOD_API_KEY env var)")
    p.add_argument("--name", required=True)
    p.add_argument("--gpu-id", action="append", required=True)
    p.add_argument("--cloud", action="append", default=None)
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--disk", type=int, default=200)
    p.add_argument("--min-ram", type=int, default=48)
    p.add_argument("--min-vcpu", type=int, default=8)
    p.add_argument("--min-cuda", default="12.8")
    p.add_argument("--min-pcie-gen", type=int, default=4, help="Reject pods below this PCIe Gen (0 to disable)")
    p.add_argument("--min-pcie-width", type=int, default=16, help="Reject pods below this active PCIe width unless H2D>=18 GB/s")
    p.add_argument("--max-pcie-rerolls", type=int, default=6, help="Max discard-and-recreate loops for PCIe/CUDA gate")
    p.add_argument("--retry-seconds", type=int, default=0)
    p.add_argument("--remote-dir", required=True)
    p.add_argument("--upload", action="append", required=True)
    p.add_argument("--remote-cmd", required=True)
    p.add_argument("--remote-artifact", required=True)
    p.add_argument("--local-dest", required=True)
    p.add_argument("--pubkey", default="~/.ssh/id_ed25519.pub")
    p.add_argument("--privkey", default="~/.ssh/id_ed25519")
    p.add_argument("--attach-pod", default="", help="Attach to an existing running pod ID instead of creating a new one (still deletes in finally)")
    args = p.parse_args()

    key = pathlib.Path(args.key_file).read_text().strip() if args.key_file else os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("RunPod API key not provided via --key-file or RUNPOD_API_KEY env var")
    pubkey = pathlib.Path(args.pubkey).expanduser().read_text().strip()
    privkey = str(pathlib.Path(args.privkey).expanduser())
    clouds = args.cloud or ["SECURE", "COMMUNITY"]
    dest = pathlib.Path(args.local_dest)
    dest.mkdir(parents=True, exist_ok=True)

    pod_id = None
    t_pod_start = time.time()
    try:
        if args.attach_pod:
            pod_id = args.attach_pod.strip()
            _, pod_resp = api_call(key, "GET", f"/pods/{pod_id}")
            cloud = pod_resp.get("cloud", "UNKNOWN")
            gid = (pod_resp.get("gpu") or {}).get("id", args.gpu_id[0])
            print(f"[{args.name}] Attached to existing pod {pod_id} ({gid} on {cloud}, ${pod_resp.get('cost')}/hr)", flush=True)
            transport, user, host, port = wait_ready(key, args.name, pod_id, privkey)
        else:
            for reroll in range(1, args.max_pcie_rerolls + 1):
                pod_id, cloud, gid, pod_resp = create_pod_with_retry(
                    key, args.name, args.gpu_id, args.disk, args.min_ram, args.min_vcpu,
                    pubkey, clouds, args.image, args.retry_seconds, min_cuda=args.min_cuda,
                )
                t_pod_start = time.time()
                try:
                    transport, user, host, port = wait_ready(key, args.name, pod_id, privkey)
                    ok, reason = check_pcie_and_cuda(
                        key, args.name, pod_id, transport, user, host, port, privkey,
                        args.min_pcie_gen, args.min_pcie_width,
                    )
                    if not ok:
                        print(f"[{args.name}] DISCARDING pod {pod_id} (reroll {reroll}/{args.max_pcie_rerolls}): {reason}", flush=True)
                        delete_pod(key, args.name, pod_id)
                        pod_id = None
                        if reroll == args.max_pcie_rerolls:
                            raise RuntimeError(f"[{args.name}] Exhausted {args.max_pcie_rerolls} rerolls: {reason}")
                        time.sleep(5)
                        continue
                    print(f"[{args.name}] Hardware gate PASSED: {reason}", flush=True)
                    break
                except Exception as e:
                    print(f"[{args.name}] Boot/gate failed for {pod_id} (reroll {reroll}/{args.max_pcie_rerolls}): {e}", flush=True)
                    delete_pod(key, args.name, pod_id)
                    pod_id = None
                    if reroll == args.max_pcie_rerolls:
                        raise
                    time.sleep(5)

        (dest / "pod_info.json").write_text(json.dumps(pod_resp, indent=2))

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
                fallback = f"tar --exclude=models --exclude=llama.cpp --exclude=ninfer --exclude=basalt --exclude='*.gguf' --exclude='*.strata' --exclude='*.ninfer' --exclude='*.basalt' -czf /tmp/partial.tar.gz -C {parent} results logs scripts 2>/dev/null || true"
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
                "cost_per_hr": pod_resp.get("cost"),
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
