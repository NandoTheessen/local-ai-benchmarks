#!/usr/bin/env python3
"""
Linux/CUDA telemetry helper shared by bench.py, stage12.py, and stage34.py.
Samples NVIDIA GPU VRAM/power/temp/clocks/util + host process RSS/RAM/swap + disk read MB/s.
"""
import ctypes
import glob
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
                "--query-gpu=memory.used,memory.total,power.draw,temperature.gpu,clocks.gr,clocks.mem,utilization.gpu",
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
            "vram_total_mib": fval(parts[1]),
            "gpu_power_w": fval(parts[2]),
            "gpu_temp_c": fval(parts[3]),
            "gpu_clk_mhz": fval(parts[4]),
            "mem_clk_mhz": fval(parts[5]),
            "gpu_util_pct": fval(parts[6]),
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
        free_pct = round(100.0 * avail / tot, 1)
    except Exception:
        swap_used_gb, free_pct = 0.0, None

    rss_gib = None
    if pid is not None:
        try:
            for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss_gib = round(int(line.split()[1]) / (1024 * 1024), 3)
                    break
        except Exception:
            pass
    return {"rss_gib": rss_gib, "free_pct": free_pct, "swap_gb": swap_used_gb}


def _read_disk_sectors():
    # Sum sectors read across physical block devices in /proc/diskstats
    tot = 0
    try:
        for line in pathlib.Path("/proc/diskstats").read_text().splitlines():
            parts = line.split()
            if len(parts) < 14:
                continue
            name = parts[2]
            if name.startswith(("nvme", "sd", "vd", "xvd")) and not name[-1].isdigit() or (
                name.startswith("nvme") and "p" not in name
            ):
                tot += int(parts[5])  # sectors read (512 bytes each)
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


def evict_model_page_cache(model_dir):
    """
    Evict GGUF files from Linux page cache using posix_fadvise(POSIX_FADV_DONTNEED),
    which works inside unprivileged Docker containers without writing /proc/sys/vm/drop_caches.
    Uses Linux mincore() to verify before/after resident page ratio.
    """
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    PROT_READ = 1
    MAP_SHARED = 1
    POSIX_FADV_DONTNEED = 4
    page_size = os.sysconf("SC_PAGE_SIZE")

    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.posix_fadvise.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]

    results = []
    for fn in sorted(glob.glob(os.path.join(model_dir, "*.gguf"))):
        n = os.path.getsize(fn)
        fd = os.open(fn, os.O_RDONLY)
        addr = libc.mmap(None, n, PROT_READ, MAP_SHARED, fd, 0)
        pages = (n + page_size - 1) // page_size

        def resident_frac():
            vec = ctypes.create_string_buffer(pages)
            rc = libc.mincore(addr, n, vec)
            if rc != 0:
                return -1.0
            raw = vec.raw
            # On Linux mincore sets bit 0 (0 or 1); handle any odd byte defensively
            return sum(raw.count(x) for x in range(1, 256, 2)) / pages

        before = resident_frac()
        libc.munmap(addr, n)
        try:
            os.fdatasync(fd)
        except OSError:
            pass
        rc = libc.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)
        # Re-mmap briefly to verify residency after fadvise
        addr2 = libc.mmap(None, n, PROT_READ, MAP_SHARED, fd, 0)
        after = resident_frac()
        libc.munmap(addr2, n)
        os.close(fd)
        line = f"{os.path.basename(fn)[-24:]} in page cache: {before:.0%} -> {after:.0%} (fadvise rc={rc})"
        print("  ", line, flush=True)
        results.append(line)
    return results
