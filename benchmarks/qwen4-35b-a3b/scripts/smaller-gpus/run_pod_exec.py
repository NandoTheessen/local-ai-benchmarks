#!/usr/bin/env python3
"""
RunPod v2 /exec-based job runner for CGNAT / no-public-IP Community pods (like RTX 5080).
Uses POST /v2/pods/{id}/exec to upload scripts, launch detached job, wait for completion,
pull base64-encoded artifact tarball, and ALWAYS terminate the pod in finally.
"""
import argparse
import base64
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

BASE = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"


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


def pod_exec(key, pod_id, cmd_list, env=None, timeout_s=20):
    body = {"command": cmd_list, "timeoutSeconds": timeout_s}
    if env:
        body["env"] = env
    code, resp = api_call(key, "POST", f"/pods/{pod_id}/exec", body, timeout=timeout_s + 20)
    if code != 200:
        raise RuntimeError(f"exec HTTP {code}: {resp}")
    return resp


def delete_pod(key, name, pod_id):
    for _ in range(3):
        code, resp = api_call(key, "DELETE", f"/pods/{pod_id}")
        print(f"[{name}] DELETE /pods/{pod_id} -> HTTP {code}", flush=True)
        if code in (200, 202, 204, 404):
            return
        time.sleep(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key-file", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--gpu-id", action="append", required=True)
    p.add_argument("--cloud", action="append", default=None)
    p.add_argument("--disk", type=int, default=100)
    p.add_argument("--min-ram", type=int, default=32)
    p.add_argument("--min-vcpu", type=int, default=4)
    p.add_argument("--min-cuda", default="12.8")
    p.add_argument("--remote-dir", required=True)
    p.add_argument("--upload", action="append", required=True)
    p.add_argument("--remote-cmd", required=True)
    p.add_argument("--remote-artifact", required=True)
    p.add_argument("--local-dest", required=True)
    args = p.parse_args()

    key = pathlib.Path(args.key_file).read_text().strip()
    clouds = args.cloud or ["COMMUNITY", "SECURE"]
    dest = pathlib.Path(args.local_dest)
    dest.mkdir(parents=True, exist_ok=True)

    pod_id = None
    t0 = time.time()
    try:
        # 1. Create pod (no public IP needed)
        for gid in args.gpu_id:
            for cloud in clouds:
                payload = {
                    "name": args.name,
                    "image": IMAGE,
                    "cloud": cloud,
                    "gpu": {
                        "id": gid,
                        "count": 1,
                        "minCudaVersion": args.min_cuda,
                        "minRamPerGpu": args.min_ram,
                        "minVcpuCountPerGpu": args.min_vcpu,
                    },
                    "disk": args.disk,
                }
                code, resp = api_call(key, "POST", "/pods", payload)
                if code in (200, 201):
                    pod_id = resp["id"]
                    print(f"[{args.name}] Created pod {pod_id} on {cloud} ({gid})", flush=True)
                    break
                print(f"[{args.name}] Create {gid} on {cloud} failed ({code}): {str(resp)[:180]}", flush=True)
            if pod_id:
                break
        if not pod_id:
            raise RuntimeError("Could not create pod")
        t0 = time.time()

        # 2. Wait for RUNNING + exec ready
        ready = False
        while time.time() - t0 < 360:
            code, pod = api_call(key, "GET", f"/pods/{pod_id}")
            status = (pod or {}).get("status") if code == 200 else f"HTTP {code}"
            if status == "RUNNING":
                try:
                    r = pod_exec(key, pod_id, ["bash", "-c", "echo EXEC_READY && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"], timeout_s=15)
                    if r.get("exitCode") == 0 and "EXEC_READY" in r.get("stdout", ""):
                        print(f"[{args.name}] exec ready in {time.time()-t0:.1f}s: {r['stdout'].strip()}", flush=True)
                        ready = True
                        break
                except Exception as e:
                    print(f"[{args.name}] t+{time.time()-t0:.0f}s status={status} exec not ready yet: {str(e)[:100]}", flush=True)
            else:
                print(f"[{args.name}] t+{time.time()-t0:.0f}s status={status}", flush=True)
            time.sleep(5)
        if not ready:
            raise RuntimeError("Timed out waiting for exec readiness")

        # 3. Upload scripts via chunked base64 over exec
        pod_exec(key, pod_id, ["mkdir", "-p", args.remote_dir])
        for local_path in args.upload:
            lp = pathlib.Path(local_path)
            b64 = base64.b64encode(lp.read_bytes()).decode()
            target = f"{args.remote_dir}/{lp.name}"
            pod_exec(key, pod_id, ["rm", "-f", target])
            # Split into 12KB env chunks (under 16384 limit)
            for i in range(0, len(b64), 12000):
                chunk = b64[i:i + 12000]
                r = pod_exec(key, pod_id, ["bash", "-c", f'printf "%s" "$CHUNK" | base64 -d >> "{target}"'], env={"CHUNK": chunk})
                if r.get("exitCode") != 0:
                    raise RuntimeError(f"Upload failed for {lp.name}: {r}")
            print(f"[{args.name}] Uploaded {lp.name} ({lp.stat().st_size} bytes)", flush=True)
        pod_exec(key, pod_id, ["bash", "-c", f"chmod +x {args.remote_dir}/*.sh {args.remote_dir}/*.py 2>/dev/null || true"])

        # 4. Launch detached remote job
        launch = f"nohup bash -c '{args.remote_cmd}; echo $? > /root/bench/EXIT_CODE' > /root/bench/runner.log 2>&1 </dev/null & echo $! > /root/bench/runner.pid && sleep 1 && cat /root/bench/runner.pid"
        r = pod_exec(key, pod_id, ["bash", "-c", launch])
        pid = r.get("stdout", "").strip()
        print(f"[{args.name}] Launched background runner pid={pid}", flush=True)

        # 5. Wait for EXIT_CODE file (checking every 20s, printing tail progress)
        last_lines = 0
        exit_code = None
        while time.time() - t0 < 2400:
            time.sleep(20)
            st = pod_exec(key, pod_id, ["bash", "-c", "wc -l < /root/bench/runner.log 2>/dev/null || echo 0; echo '---EXIT---'; cat /root/bench/EXIT_CODE 2>/dev/null || echo RUNNING; echo '---TAIL---'; tail -n 5 /root/bench/runner.log 2>/dev/null || true"])
            out = st.get("stdout", "")
            parts = out.split("---EXIT---")
            nlines = int(parts[0].strip() or 0)
            rest = parts[1].split("---TAIL---")
            status_str = rest[0].strip()
            tail = rest[1].strip() if len(rest) > 1 else ""
            if nlines != last_lines or status_str != "RUNNING":
                print(f"[{args.name}] t+{(time.time()-t0)/60:.1f}m lines={nlines} state={status_str} | {tail.splitlines()[-1] if tail else ''}", flush=True)
                last_lines = nlines
            if status_str != "RUNNING":
                exit_code = int(status_str)
                break
        if exit_code is None:
            raise RuntimeError("Timed out waiting for remote job")

        # 6. Download artifact tarball via base64 over exec (chunked if large)
        sz_r = pod_exec(key, pod_id, ["bash", "-c", f"test -s '{args.remote_artifact}' && wc -c < '{args.remote_artifact}'"], timeout_s=15)
        if sz_r.get("exitCode") == 0 and sz_r.get("stdout", "").strip().isdigit():
            sz = int(sz_r["stdout"].strip())
            b64_parts = []
            chunk_bytes = 24000  # ~32 KB base64 per exec call, safely below truncation limit
            for offset in range(0, sz, chunk_bytes):
                dl = pod_exec(key, pod_id, ["bash", "-c", f"dd if='{args.remote_artifact}' bs=1 skip={offset} count={chunk_bytes} 2>/dev/null | base64 -w0"], timeout_s=25)
                if dl.get("exitCode") != 0 or dl.get("truncated"):
                    raise RuntimeError(f"Chunk download failed at offset={offset}: exit={dl.get('exitCode')} trunc={dl.get('truncated')}")
                b64_parts.append(dl.get("stdout", "").strip())
            tar_bytes = b"".join(base64.b64decode(p) for p in b64_parts if p)
            local_tar = dest / pathlib.Path(args.remote_artifact).name
            local_tar.write_bytes(tar_bytes)
            raw_dir = dest / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            import tarfile, io
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
                tf.extractall(raw_dir)
            (dest / "run_meta.json").write_text(json.dumps({
                "name": args.name, "pod_id": pod_id, "cloud": cloud, "gpu_id": gid,
                "billable_s": round(time.time() - t0, 1), "exit_code": exit_code, "transport": "exec",
            }, indent=2))
            print(f"[{args.name}] Downloaded {len(tar_bytes):,} bytes & extracted to {raw_dir} (billable ~{(time.time()-t0)/60:.1f}m)", flush=True)
        else:
            # Save runner.log for debugging
            log_r = pod_exec(key, pod_id, ["tail", "-n", "120", "/root/bench/runner.log"])
            (dest / "runner_tail.log").write_text(log_r.get("stdout", ""))
            raise RuntimeError(f"Artifact missing or empty (exit={exit_code}, sz_out={sz_r})")
        if exit_code != 0:
            sys.exit(exit_code)
    finally:
        if pod_id:
            delete_pod(key, args.name, pod_id)


if __name__ == "__main__":
    main()
