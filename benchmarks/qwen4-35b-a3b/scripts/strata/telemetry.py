#!/usr/bin/env python3
"""
Enhanced Linux/CUDA telemetry helper for Strata & llama.cpp benchmarks.
Samples NVIDIA GPU VRAM/power/power_limit/temp/clocks/util/PCIe link + host RAM/RSS/swap + disk MB/s.
"""
import json
import os
import pathlib
import subprocess
import threading
import time


def nvidia_snapshot():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,power.draw,power.limit,temperature.gpu,clocks.gr,clocks.mem,utilization.gpu,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]

        def fval(x):
            try:
                return float(x)
            except Exception:
                return None

        return {
            "vram_used_mib": fval(parts[0]),
            "vram_free_mib": fval(parts[1]),
            "vram_total_mib": fval(parts[2]),
            "gpu_power_w": fval(parts[3]),
            "gpu_power_limit_w": fval(parts[4]),
            "gpu_temp_c": fval(parts[5]),
            "gpu_clk_mhz": fval(parts[6]),
            "mem_clk_mhz": fval(parts[7]),
            "gpu_util_pct": fval(parts[8]),
            "pcie_gen": fval(parts[9]),
            "pcie_width": fval(parts[10]),
        }
    except Exception:
        return {}


def host_mem_snapshot(pid=None):
    info = {}
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            info[k.strip()] = int(v.strip().split()[0])  # KiB
        tot = info.get("MemTotal", 1)
        avail = info.get("MemAvailable", 0)
        swap_tot = info.get("SwapTotal", 0)
        swap_free = info.get("SwapFree", 0)
        swap_used_gb = round(max(0, swap_tot - swap_free) / (1024 * 1024), 3)
        ram_used_gib = round(max(0, tot - avail) / (1024 * 1024), 3)
        free_pct = round(100.0 * avail / tot, 1)
    except Exception:
        swap_used_gb, ram_used_gib, free_pct = 0.0, None, None

    rss_gib = None
    if pid is not None:
        try:
            for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss_gib = round(int(line.split()[1]) / (1024 * 1024), 3)
                    break
        except Exception:
            pass
    return {
        "rss_gib": rss_gib,
        "ram_used_gib": ram_used_gib,
        "free_pct": free_pct,
        "swap_gb": swap_used_gb,
    }


def _read_disk_sectors():
    tot = 0
    try:
        for line in pathlib.Path("/proc/diskstats").read_text().splitlines():
            parts = line.split()
            if len(parts) < 14:
                continue
            name = parts[2]
            if (name.startswith(("sd", "vd", "xvd")) and not name[-1].isdigit()) or (
                name.startswith("nvme") and "p" not in name
            ):
                tot += int(parts[5])
    except Exception:
        pass
    return tot


class HealthMonitor:
    def __init__(self, out_path, cur_ref, interval=2.0):
        self.out_path = pathlib.Path(out_path)
        self.cur = cur_ref
        self.interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def _loop(self):
        prev_sec = _read_disk_sectors()
        prev_t = time.time()
        with open(self.out_path, "a") as f:
            while not self._stop.is_set():
                time.sleep(self.interval)
                now = time.time()
                sec = _read_disk_sectors()
                dt = max(now - prev_t, 0.1)
                disk_mb_s = round(max(0, sec - prev_sec) * 512 / (1024 * 1024) / dt, 2)
                prev_sec, prev_t = sec, now

                p = self.cur.get("p")
                pid = p.pid if (p is not None and p.poll() is None) else self.cur.get("pid")
                rec = {
                    "t": round(now, 2),
                    "run": self.cur.get("name", ""),
                    "disk_mb_s": disk_mb_s,
                }
                rec.update(host_mem_snapshot(pid))
                rec.update(nvidia_snapshot())
                f.write(json.dumps(rec) + "\n")
                f.flush()


def collect_host_fingerprint(stream_bw_path=None):
    def sh(cmd):
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

    cgroup_quota = None
    try:
        parts = pathlib.Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            cgroup_quota = round(int(parts[0]) / int(parts[1]), 2)
    except Exception:
        pass

    return {
        "gpu": sh(
            "nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,power.default_limit,power.max_limit,compute_cap,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current --format=csv,noheader"
        ),
        "cpu_model": sh("lscpu | grep 'Model name' | head -n1"),
        "lscpu_summary": sh("lscpu | grep -E 'CPU\\(s\\):|Thread|Core|Socket|NUMA|MHz'"),
        "os_cpu_count": os.cpu_count(),
        "cgroup_quota": cgroup_quota,
        "cgroup_cpuset": sh("cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null"),
        "ram_total": sh("free -h | awk '/Mem:/ {print $2}'"),
        "stream_bw": (
            pathlib.Path(stream_bw_path).read_text().splitlines()
            if stream_bw_path and pathlib.Path(stream_bw_path).exists()
            else []
        ),
    }
