#!/usr/bin/env python3
"""
Fault-tolerant RunPod v2 job runner with GUARANTEED pod deletion in finally:.
Supports direct SSH + /v2/pods/{id}/exec CGNAT fallback, PCIe Gen/Width hardware gate,
and host RAM >= 32 GB verification.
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


def pod_exec(key, pod_id, cmd_list, timeout_s=24, retries=6):
    clamped = max(1, min(int(timeout_s), 25))
    body = {"command": cmd_list, "timeoutSeconds": clamped}
    for attempt in range(retries):
        code, resp = api_call(key, "POST", f"/pods/{pod_id}/exec", body, timeout=clamped + 20)
        if code == 200:
            return resp
        if code in (429, 502, 503, 504) and attempt < retries - 1:
            wait_s = min(10.0, 1.2 * (attempt + 1))
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"exec HTTP {code}: {str(resp)[:250]}")
    raise RuntimeError("exec exhausted retries")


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
                    host, port, user = direct["host"], str(direct["port"]), direct.get("username", "root")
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
                if time.time() - running_since >= 25:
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
    import io, tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for up in uploads:
            p = pathlib.Path(up)
            tf.add(str(p), arcname=p.name)
    b64 = base64.b64encode(buf.getvalue()).decode()
    pod_exec(key, pod_id, ["bash", "-lc", f"mkdir -p {remote_dir} && rm -f /tmp/_up.tgz.b64"], timeout_s=15)
    chunk = 3600
    for i in range(0, len(b64), chunk):
        part = b64[i:i + chunk]
        pod_exec(key, pod_id, ["bash", "-lc", f"printf '%s' '{part}' >> /tmp/_up.tgz.b64"], timeout_s=15)
        time.sleep(0.5)
    pod_exec(
        key, pod_id,
        ["bash", "-lc", f"base64 -d /tmp/_up.tgz.b64 | tar -xzf - -C {remote_dir} && rm -f /tmp/_up.tgz.b64 && chmod +x {remote_dir}/*.sh {remote_dir}/*.py 2>/dev/null || true"],
        timeout_s=20,
    )
    print(f"[{name}] Uploaded {len(uploads)} files ({len(buf.getvalue()):,} B tgz) via /exec in {(len(b64)+chunk-1)//chunk} chunks", flush=True)

    logf, rcf = f"{remote_dir}/_job_stdout.log", f"{remote_dir}/_job_exit.code"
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
            ["bash", "-lc", f"tar --exclude=models --exclude='*.ninfer' --exclude='*.basalt' --exclude='*.gguf' --exclude='*.strata' -czf /tmp/partial.tar.gz -C {parent} results logs scripts 2>/dev/null || true"],
            timeout_s=25,
        )
        target_remote = "/tmp/partial.tar.gz"
        chk = pod_exec(key, pod_id, ["bash", "-lc", f"wc -c < {target_remote}"], timeout_s=15)
        sz_str = (chk.get("stdout") or "").strip()
    total_bytes = int(sz_str)
    local_tar = dest / pathlib.Path(target_remote).name
    print(f"[{name}] Pulling {target_remote} ({total_bytes:,} bytes) via /exec...", flush=True)
    raw_chunks = []
    for off in range(0, total_bytes, 36000):
        r = pod_exec(key, pod_id, ["bash", "-lc", f"dd if={target_remote} bs=1 skip={off} count=36000 2>/dev/null | base64 -w0"], timeout_s=24)
        raw_chunks.append(base64.b64decode((r.get("stdout") or "").strip()))
        time.sleep(0.35)
    local_tar.write_bytes(b"".join(raw_chunks))
    return exit_code, local_tar


def check_hardware_gate(key, name, pod_id, transport, user, host, port, privkey, min_pcie_gen, min_pcie_width, min_ram_gib=29.0):
    probe = (
        "nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max,pcie.link.width.current "
        "--format=csv,noheader,nounits && "
        "python3 -c \"import ctypes, pathlib, time; "
        "mi={l.split(':')[0].strip(): int(l.split(':')[1].strip().split()[0]) for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if ':' in l}; "
        "cg_raw=pathlib.Path('/sys/fs/cgroup/memory.max').read_text().strip() if pathlib.Path('/sys/fs/cgroup/memory.max').exists() else 'max'; "
        "cg_gib=(int(cg_raw)/(1024**3)) if cg_raw.isdigit() else 9999.0; "
        "tot_gib=min(mi.get('MemTotal',0)/(1024**2), cg_gib); "
        "h2d=-1.0\n"
        "try:\n"
        " import torch; assert torch.cuda.is_available(), 'CUDA_UNAVAILABLE'\n"
        " x=torch.empty(128*1024*1024,dtype=torch.uint8,pin_memory=True); y=torch.empty(128*1024*1024,dtype=torch.uint8,device='cuda')\n"
        " y.copy_(x); torch.cuda.synchronize(); t0=time.perf_counter()\n"
        " [y.copy_(x) for _ in range(4)]; torch.cuda.synchronize()\n"
        " h2d=(4*128/1024.0)/(time.perf_counter()-t0)\n"
        "except ImportError:\n"
        " rc=ctypes.CDLL('libcuda.so.1').cuInit(0); assert rc==0, f'CUDA_UNAVAILABLE rc={rc}'\n"
        "print(f'RAM_GIB={tot_gib:.1f} H2D_GBPS={h2d:.1f}')\""
    )
    if transport == "ssh":
        rc = subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", probe], capture_output=True, text=True, timeout=45)
        out, ok_rc = (rc.stdout or "") + "\n" + (rc.stderr or ""), (rc.returncode == 0)
    else:
        r = pod_exec(key, pod_id, ["bash", "-lc", probe], timeout_s=24)
        out, ok_rc = (r.get("stdout") or "") + "\n" + (r.get("stderr") or ""), (r.get("exitCode") == 0)

    lines = [l.strip() for l in out.splitlines() if l.strip()]
    print(f"[{name}] Hardware gate: {' | '.join(lines[:3])}", flush=True)
    if not ok_rc or "CUDA_UNAVAILABLE" in out or "RAM_GIB=" not in out:
        return False, f"CUDA check failed: {out[-300:]}"

    parts = [p.strip() for p in lines[0].split(",")]
    gen_max, width_cur = int(parts[2]), int(parts[4])
    ram_gib, h2d = 0.0, -1.0
    for l in lines:
        if "RAM_GIB=" in l:
            for tok in l.split():
                if tok.startswith("RAM_GIB="):
                    ram_gib = float(tok.split("=", 1)[1])
                elif tok.startswith("H2D_GBPS="):
                    h2d = float(tok.split("=", 1)[1])

    if ram_gib < min_ram_gib:
        return False, f"RAM {ram_gib:.1f} GiB < required {min_ram_gib:.1f} GiB (need >=32 GB RAM host)"
    if min_pcie_gen and gen_max < min_pcie_gen:
        return False, f"PCIe Gen {gen_max} < required Gen {min_pcie_gen}"
    if min_pcie_width and width_cur < min_pcie_width and (h2d >= 0 and h2d < 18.0):
        return False, f"PCIe x{width_cur} (H2D={h2d:.1f} GB/s) < required x{min_pcie_width}"
    h2d_str = f"H2D={h2d:.1f} GB/s" if h2d >= 0 else "CUDA driver OK (no torch)"
    return True, f"RAM={ram_gib:.1f} GiB, PCIe Gen{gen_max} x{width_cur} ({h2d_str}) OK"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key-file", default="")
    p.add_argument("--name", required=True)
    p.add_argument("--gpu-id", action="append", required=True)
    p.add_argument("--cloud", action="append", default=None)
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--disk", type=int, default=110)
    p.add_argument("--min-ram", type=int, default=32)
    p.add_argument("--min-vcpu", type=int, default=6)
    p.add_argument("--min-cuda", default="12.8")
    p.add_argument("--min-pcie-gen", type=int, default=4)
    p.add_argument("--min-pcie-width", type=int, default=16)
    p.add_argument("--max-pcie-rerolls", type=int, default=4)
    p.add_argument("--retry-seconds", type=int, default=0)
    p.add_argument("--remote-dir", required=True)
    p.add_argument("--upload", action="append", required=True)
    p.add_argument("--remote-cmd", required=True)
    p.add_argument("--remote-artifact", required=True)
    p.add_argument("--local-dest", required=True)
    p.add_argument("--pubkey", default="~/.ssh/id_ed25519.pub")
    p.add_argument("--privkey", default="~/.ssh/id_ed25519")
    args = p.parse_args()

    key = pathlib.Path(args.key_file).read_text().strip() if args.key_file else os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("RunPod API key missing (RUNPOD_API_KEY env var or --key-file)")
    pubkey = pathlib.Path(args.pubkey).expanduser().read_text().strip()
    privkey = str(pathlib.Path(args.privkey).expanduser())
    clouds = args.cloud or ["SECURE", "COMMUNITY"]
    dest = pathlib.Path(args.local_dest)
    dest.mkdir(parents=True, exist_ok=True)

    pod_id = None
    t_pod_start = time.time()
    try:
        for reroll in range(1, args.max_pcie_rerolls + 1):
            pod_id, cloud, gid, pod_resp = create_pod_with_retry(
                key, args.name, args.gpu_id, args.disk, args.min_ram, args.min_vcpu,
                pubkey, clouds, args.image, args.retry_seconds, min_cuda=args.min_cuda,
            )
            t_pod_start = time.time()
            try:
                transport, user, host, port = wait_ready(key, args.name, pod_id, privkey)
                ok, reason = check_hardware_gate(
                    key, args.name, pod_id, transport, user, host, port, privkey,
                    args.min_pcie_gen, args.min_pcie_width, min_ram_gib=max(28.0, args.min_ram - 3.0),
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
            exit_code = subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", port, f"{user}@{host}", args.remote_cmd]).returncode
            print(f"[{args.name}] Remote command exited {exit_code}", flush=True)
            local_tar = dest / pathlib.Path(args.remote_artifact).name
            dl = subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", port, f"{user}@{host}:{args.remote_artifact}", str(local_tar)])
            if dl.returncode != 0:
                parent = str(pathlib.Path(args.remote_dir).parent)
                fallback = f"tar --exclude=models --exclude='*.ninfer' --exclude='*.basalt' --exclude='*.gguf' --exclude='*.strata' -czf /tmp/partial.tar.gz -C {parent} results logs scripts 2>/dev/null || true"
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
