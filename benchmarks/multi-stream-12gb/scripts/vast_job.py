#!/usr/bin/env python3
"""
Fault-tolerant Vast.ai REST API v0 job runner for real physical 12 GB GPUs
(RTX 5070 12 GB Blackwell, RTX 3080 Ti / RTX 3060 12 GB Ampere, RTX 4070 Ti 12 GB Ada)
with >=32 GB System RAM, fast NVMe, PCIe Gen4+, and GUARANTEED instance deletion in finally:.

Reads Vast.ai API key from --key-file or VAST_API_KEY env var (never prints or logs it).
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API_BASE = "https://console.vast.ai/api/v0"
V1_BASE = "https://console.vast.ai/api/v1"
PUBLIC_BASE = "https://cloud.vast.ai/api/v0"
DEFAULT_IMAGE = "vastai/pytorch:cuda-13.0.3-auto"
SSH_OPTS = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=10",
]


def api_call(key, method, path, body=None, timeout=30, base=API_BASE):
    url = base + path
    headers = {
        "Authorization": f"Bearer {key}",
        "User-Agent": "curl/8.5.0",
        "Accept": "application/json",
    }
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


def search_best_offers(gpu_name, *, min_ram_gb=30, min_disk_gb=110, max_price=0.45, min_pcie_bw=10.0, min_disk_bw=1500.0, min_inet_mbps=300.0, min_cuda=12.8, exclude_geos=None, prefer_offer_id=None, single_gpu_only=False):
    q = {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "num_gpus": {"eq": 1},
        "gpu_name": {"eq": gpu_name},
        "cpu_ram": {"gte": int(min_ram_gb * 1024)},
        "disk_space": {"gte": int(min_disk_gb)},
        "dph_total": {"lte": float(max_price)},
        "cuda_max_good": {"gte": float(min_cuda)},
        "order": [["dph_total", "asc"]],
        "limit": 40,
    }
    url = f"{PUBLIC_BASE}/bundles/?q=" + urllib.parse.quote(json.dumps(q))
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0", "Accept": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
    offers = d.get("offers") or []
    # Exclude mainland China and any user-excluded regions (e.g. slow BC Canada rack)
    excl = [x.lower() for x in (exclude_geos or []) if x]
    def _ok_geo(o):
        g = str(o.get("geolocation") or "").strip()
        gl = g.lower()
        if g.endswith(", CN") or "china" in gl:
            return False
        if single_gpu_only and float(o.get("gpu_frac") or 0.0) < 0.99:
            return False
        return not any(e in gl for e in excl)
    offers = [o for o in offers if _ok_geo(o)]

    # Score offers: prefer PCIe Gen4/5 x16 (>=18 GB/s), fast NVMe (>=2500 MB/s), fast inet (>=450 Mbps), low $/hr
    def score(o):
        if prefer_offer_id and int(o.get("id", -1)) == int(prefer_offer_id):
            return (-1.0, 0.0, 0.0, 0.0)
        pcie = o.get("pcie_bw") or 0.0
        disk = o.get("disk_bw") or 0.0
        inet = o.get("inet_down") or 0.0
        price = o.get("dph_total") or 9.99
        # Lower score is better
        pen = 0.0
        if pcie < 18.0:
            pen += 2.0
        if pcie < min_pcie_bw:
            pen += 10.0
        if disk < min_disk_bw:
            pen += 5.0
        if inet < min_inet_mbps:
            pen += 3.0
        return (pen, price, -pcie, -disk)

    offers.sort(key=score)
    return offers


def ensure_ssh_key(key, pubkey_str):
    """Attach SSH public key to Vast.ai account if not already present."""
    code, resp = api_call(key, "GET", "/ssh/")
    if code == 200 and isinstance(resp, list):
        for item in resp:
            if pubkey_str.split()[1] in (item.get("public_key") or ""):
                return
    c2, r2 = api_call(key, "POST", "/ssh/", {"ssh_key": pubkey_str})
    print(f"  [Vast SSH key] POST /ssh/ -> HTTP {c2}", flush=True)


def create_instance(key, offer_id, *, image, disk_gb, label):
    payload = {
        "client_id": "me",
        "image": image,
        "disk": int(disk_gb),
        "runtype": "ssh",
        "label": label,
        "onstart": "mkdir -p /root/msbench/scripts",
    }
    code, resp = api_call(key, "PUT", f"/asks/{offer_id}/", payload, base=API_BASE)
    if code not in (200, 201) or not isinstance(resp, dict) or not resp.get("new_contract"):
        c2, r2 = api_call(key, "PUT", f"/asks/{offer_id}/", payload, base=V1_BASE)
        if c2 in (200, 201) and isinstance(r2, dict) and r2.get("new_contract"):
            return int(r2["new_contract"])
        raise RuntimeError(f"Vast create failed for offer {offer_id} (v0={code}:{str(resp)[:200]} v1={c2}:{str(r2)[:200]})")
    return int(resp["new_contract"])


def destroy_instance(key, label, inst_id):
    for _ in range(4):
        code, resp = api_call(key, "DELETE", f"/instances/{inst_id}/", base=V1_BASE)
        if code in (404, 405):
            code, resp = api_call(key, "DELETE", f"/instances/{inst_id}/", base=API_BASE)
        print(f"[{label}] DELETE /instances/{inst_id}/ -> HTTP {code}", flush=True)
        if code in (200, 202, 204, 404):
            time.sleep(2)
            c2, r2 = api_call(key, "GET", "/instances/", base=V1_BASE)
            if c2 == 200 and isinstance(r2, dict):
                insts = r2.get("instances") or []
                still = [x["id"] for x in insts if x.get("id") == inst_id]
                print(f"[{label}] Post-delete: still_present={bool(still)}, active_vast_instances={len(insts)}", flush=True)
            return
        time.sleep(3)
    print(f"[{label}] WARNING: destroy failed for {inst_id}: {resp}", file=sys.stderr, flush=True)


def wait_ssh_ready(key, label, inst_id, privkey, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        code, resp = api_call(key, "GET", f"/instances/{inst_id}/", base=V1_BASE)
        if code != 200:
            code, resp = api_call(key, "GET", f"/instances/{inst_id}/", base=API_BASE)
        if code == 200 and isinstance(resp, dict):
            inst = resp.get("instances") or resp
            if isinstance(inst, list):
                inst = inst[0] if inst else {}
            status = inst.get("actual_status") or inst.get("cur_state")
            ssh_host = inst.get("ssh_host")
            ssh_port = inst.get("ssh_port")
            # Prefer direct public port 22 mapping when available
            ports = inst.get("ports") or {}
            if "22/tcp" in ports and ports["22/tcp"] and inst.get("public_ipaddr"):
                try:
                    ssh_host = inst["public_ipaddr"]
                    ssh_port = int(ports["22/tcp"][0]["HostPort"])
                except Exception:
                    pass
            if status == "running" and ssh_host and ssh_port:
                rc = subprocess.run(
                    [
                        "ssh", "-i", privkey, *SSH_OPTS,
                        "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
                        "-p", str(ssh_port), f"root@{ssh_host}", "echo SSH_OK",
                    ],
                    capture_output=True, text=True,
                )
                if rc.returncode == 0 and "SSH_OK" in rc.stdout:
                    print(f"[{label}] SSH ready in {time.time()-t0:.1f}s -> root@{ssh_host}:{ssh_port}", flush=True)
                    return ssh_host, str(ssh_port), inst
        time.sleep(6)
    raise RuntimeError(f"[{label}] Timed out waiting for Vast SSH on instance {inst_id}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--key-file", default="")
    p.add_argument("--name", required=True)
    p.add_argument("--gpu-name", required=True, help="Exact Vast.ai gpu_name, e.g. 'RTX 5070', 'RTX 3080 Ti', 'RTX 4070 Ti'")
    p.add_argument("--max-price", type=float, default=0.35)
    p.add_argument("--disk", type=int, default=120)
    p.add_argument("--min-ram", type=int, default=30)
    p.add_argument("--min-cuda", type=float, default=12.8)
    p.add_argument("--exclude-geo", action="append", default=[])
    p.add_argument("--prefer-offer-id", type=int, default=None)
    p.add_argument("--single-gpu-only", action="store_true")
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--remote-dir", default="/root/msbench/scripts")
    p.add_argument("--upload", action="append", required=True)
    p.add_argument("--remote-cmd", required=True)
    p.add_argument("--remote-artifact", default="/root/msbench/artifacts.tar.gz")
    p.add_argument("--local-dest", required=True)
    p.add_argument("--pubkey", default="~/.ssh/id_ed25519.pub")
    p.add_argument("--privkey", default="~/.ssh/id_ed25519")
    args = p.parse_args()

    key = pathlib.Path(args.key_file).read_text().strip() if args.key_file else os.environ.get("VAST_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Vast.ai API key missing (pass --key-file or VAST_API_KEY)")
    pubkey = pathlib.Path(args.pubkey).expanduser().read_text().strip()
    privkey = str(pathlib.Path(args.privkey).expanduser())
    dest = pathlib.Path(args.local_dest)
    dest.mkdir(parents=True, exist_ok=True)

    ensure_ssh_key(key, pubkey)
    offers = search_best_offers(
        args.gpu_name, min_ram_gb=args.min_ram, min_disk_gb=args.disk,
        max_price=args.max_price, min_cuda=args.min_cuda,
        exclude_geos=args.exclude_geo, prefer_offer_id=args.prefer_offer_id,
        single_gpu_only=args.single_gpu_only,
    )
    if not offers:
        raise RuntimeError(f"No Vast.ai offers matched {args.gpu_name} (<= ${args.max_price}/hr, >= {args.min_ram}GB RAM)")

    inst_id = None
    t_start = time.time()
    chosen_offer = None
    try:
        for attempt, offer in enumerate(offers[:5], 1):
            oid = offer["id"]
            print(
                f"[{args.name}] Trying Vast offer {oid} ({offer['gpu_name']}, ${offer.get('dph_total',0):.3f}/hr, "
                f"RAM={offer.get('cpu_ram',0)/1024:.0f}GB, PCIe Gen{offer.get('pci_gen')} x{offer.get('gpu_lanes')} "
                f"{offer.get('pcie_bw',0):.1f} GB/s, disk={offer.get('disk_bw',0):.0f} MB/s, {offer.get('geolocation')})",
                flush=True,
            )
            try:
                inst_id = create_instance(key, oid, image=args.image, disk_gb=args.disk, label=args.name)
                t_start = time.time()
                ssh_host, ssh_port, inst_info = wait_ssh_ready(key, args.name, inst_id, privkey)
                # Sanity check CUDA + disk
                chk = subprocess.run(
                    ["ssh", "-i", privkey, *SSH_OPTS, "-p", ssh_port, f"root@{ssh_host}",
                     "nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader && free -h && df -h /"],
                    capture_output=True, text=True, timeout=30,
                )
                if chk.returncode != 0:
                    raise RuntimeError(f"nvidia-smi check failed: {chk.stderr[:200]}")
                print(f"[{args.name}] Host verified:\n{chk.stdout.strip()}", flush=True)
                chosen_offer = offer
                (dest / "vast_offer.json").write_text(json.dumps({"offer": offer, "instance": inst_info}, indent=2))
                break
            except Exception as e:
                print(f"[{args.name}] Offer {oid} failed (attempt {attempt}): {e}", flush=True)
                if inst_id:
                    destroy_instance(key, args.name, inst_id)
                    inst_id = None
        if not inst_id:
            raise RuntimeError(f"[{args.name}] Failed to provision any Vast.ai {args.gpu_name} instance")

        subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", ssh_port, f"root@{ssh_host}", f"mkdir -p {args.remote_dir}"], check=True)
        subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", ssh_port, *args.upload, f"root@{ssh_host}:{args.remote_dir}/"], check=True)
        subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", ssh_port, f"root@{ssh_host}", f"chmod +x {args.remote_dir}/*.sh {args.remote_dir}/*.py 2>/dev/null || true"], check=True)

        print(f"[{args.name}] Running remote benchmark suite via SSH...", flush=True)
        exit_code = subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", ssh_port, f"root@{ssh_host}", args.remote_cmd]).returncode
        print(f"[{args.name}] Remote benchmark exited {exit_code}", flush=True)

        local_tar = dest / pathlib.Path(args.remote_artifact).name
        dl = subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", ssh_port, f"root@{ssh_host}:{args.remote_artifact}", str(local_tar)])
        if dl.returncode != 0:
            parent = str(pathlib.Path(args.remote_dir).parent)
            fallback = f"tar --exclude=models --exclude='*.ninfer' --exclude='*.basalt' --exclude='*.gguf' --exclude='*.strata' -czf /tmp/partial.tar.gz -C {parent} results logs scripts 2>/dev/null || true"
            subprocess.run(["ssh", "-i", privkey, *SSH_OPTS, "-p", ssh_port, f"root@{ssh_host}", fallback])
            local_tar = dest / "partial.tar.gz"
            subprocess.run(["scp", "-i", privkey, *SSH_OPTS, "-P", ssh_port, f"root@{ssh_host}:/tmp/partial.tar.gz", str(local_tar)])

        if local_tar.exists() and local_tar.stat().st_size > 0:
            raw_dir = dest / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["tar", "-xzf", str(local_tar), "-C", str(raw_dir)], check=True)
            (dest / "run_meta.json").write_text(json.dumps({
                "provider": "vast.ai",
                "name": args.name,
                "instance_id": inst_id,
                "gpu_name": chosen_offer.get("gpu_name"),
                "dph_total": chosen_offer.get("dph_total"),
                "billable_s": round(time.time() - t_start, 1),
                "exit_code": exit_code,
            }, indent=2))
            print(f"[{args.name}] Extracted artifacts to {raw_dir} (billable ~{(time.time()-t_start)/60:.1f} min)", flush=True)
        if exit_code != 0:
            sys.exit(exit_code)
    finally:
        if inst_id:
            destroy_instance(key, args.name, inst_id)


if __name__ == "__main__":
    main()
