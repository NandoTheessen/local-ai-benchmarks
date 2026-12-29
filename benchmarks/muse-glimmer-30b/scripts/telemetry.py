#!/usr/bin/env python3
"""
Linux/CUDA telemetry + host hardware profiler for Mistral 5 Nano benchmarks.

Provides:
  - HealthMonitor: 2s background sampling of NVIDIA VRAM/power/temp/clocks/util,
    host process RSS/free RAM/swap, and block-device read MB/s.
  - evict_model_page_cache: Evicts model artifacts (.strata, .ninfer, .basalt,
    .gguf, .safetensors, .bin) via posix_fadvise(POSIX_FADV_DONTNEED) inside
    unprivileged containers, verifying before/after residency with mincore().
  - probe_host_hardware: Captures GPU model, CUDA/driver versions, PCIe link
    gen/width, CPU model & cgroup vCPU quota, RAM size, empirical host RAM copy
    bandwidth (GB/s), and local NVMe sequential read throughput (MB/s).
"""
import ctypes
import glob
import json
import mmap
import os
import pathlib
import platform
import subprocess
import tempfile
import threading
import time

MODEL_EXTS = ("*.strata", "*.ninfer", "*.basalt", "*.gguf", "*.safetensors", "*.bin")


def _fval(x):
    try:
        return float(x)
    except Exception:
        return None


def nvidia_snapshot(gpu_index=0):
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.used,memory.total,power.draw,temperature.gpu,clocks.gr,clocks.mem,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "vram_used_mib": _fval(parts[0]),
            "vram_total_mib": _fval(parts[1]),
            "gpu_power_w": _fval(parts[2]),
            "gpu_temp_c": _fval(parts[3]),
            "gpu_clk_mhz": _fval(parts[4]),
            "mem_clk_mhz": _fval(parts[5]),
            "gpu_util_pct": _fval(parts[6]),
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
        ram_total_gib = round(tot / (1024 * 1024), 2)
        ram_avail_gib = round(avail / (1024 * 1024), 2)
        swap_used_gb = round(max(0, swap_tot - swap_free) / (1024 * 1024), 3)
        free_pct = round(100.0 * avail / tot, 1)
    except Exception:
        ram_total_gib, ram_avail_gib, swap_used_gb, free_pct = None, None, 0.0, None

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
        "ram_total_gib": ram_total_gib,
        "ram_avail_gib": ram_avail_gib,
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
                tot += int(parts[5])  # 512-byte sectors read
    except Exception:
        pass
    return tot


class HealthMonitor:
    def __init__(self, out_path, cur_ref, interval=2.0, gpu_index=0):
        self.out_path = pathlib.Path(out_path)
        self.cur = cur_ref
        self.interval = interval
        self.gpu_index = gpu_index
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
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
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
                rec.update(nvidia_snapshot(self.gpu_index))
                f.write(json.dumps(rec) + "\n")
                f.flush()


def evict_model_page_cache(model_path_or_dir):
    """
    Evict model files from Linux page cache using posix_fadvise(POSIX_FADV_DONTNEED)
    and verify before/after resident fraction via mincore().
    Accepts either a single file path or a directory (searched recursively for MODEL_EXTS).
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

    p = pathlib.Path(model_path_or_dir)
    if p.is_file():
        files = [str(p)]
    else:
        files = []
        for pat in MODEL_EXTS:
            files.extend(glob.glob(str(p / "**" / pat), recursive=True))
        files = sorted(set(files))

    results = []
    for fn in files:
        n = os.path.getsize(fn)
        if n < 1024 * 1024:  # skip tiny metadata files
            continue
        fd = os.open(fn, os.O_RDONLY)
        try:
            # Sample up to 4 GiB window for mincore check to avoid giant vector allocs on 60 GB files
            check_len = min(n, 4 * 1024 * 1024 * 1024)
            pages = (check_len + page_size - 1) // page_size

            def resident_frac():
                addr = libc.mmap(None, check_len, PROT_READ, MAP_SHARED, fd, 0)
                if addr == ctypes.c_void_p(-1).value:
                    return -1.0
                try:
                    vec = ctypes.create_string_buffer(pages)
                    rc = libc.mincore(addr, check_len, vec)
                    if rc != 0:
                        return -1.0
                    raw = vec.raw
                    return sum(raw.count(x) for x in range(1, 256, 2)) / pages
                finally:
                    libc.munmap(addr, check_len)

            before = resident_frac()
            try:
                os.fdatasync(fd)
            except OSError:
                pass
            rc = libc.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)
            after = resident_frac()
            rec = {
                "file": os.path.basename(fn),
                "size_gib": round(n / (1024**3), 2),
                "before": round(before, 4),
                "after": round(after, 4),
                "fadvise_rc": rc,
            }
            print(
                f"  evict {rec['file'][-36:]} ({rec['size_gib']} GiB): "
                f"{before:.0%} -> {after:.0%} (rc={rc})",
                flush=True,
            )
            results.append(rec)
        finally:
            os.close(fd)
    return results


def detect_cgroup_vcpus():
    try:
        parts = pathlib.Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return round(int(parts[0]) / int(parts[1]), 2)
    except Exception:
        pass
    return float(os.cpu_count() or 1)


def detect_cgroup_ram_gib():
    try:
        raw = pathlib.Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if raw != "max":
            return round(int(raw) / (1024**3), 2)
    except Exception:
        pass
    return None


def measure_ram_bandwidth_gbps(size_mb=512, repeats=3):
    """
    Quick single- & multi-threaded STREAM-like Copy probe (uses compiled C OpenMP
    if gcc is available, else falls back to Python memoryview copy).
    """
    c_src = r"""
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #include <omp.h>
    int main(int argc, char **argv) {
        size_t mb = argc > 1 ? strtoull(argv[1], NULL, 10) : 512;
        int reps = argc > 2 ? atoi(argv[2]) : 5;
        size_t n = (mb * 1024ULL * 1024ULL) / sizeof(double);
        double *a = aligned_alloc(64, n * sizeof(double));
        double *b = aligned_alloc(64, n * sizeof(double));
        if (!a || !b) return 1;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) { a[i] = (double)i * 0.5; b[i] = 0.0; }
        double best = 0.0;
        for (int r = 0; r < reps; r++) {
            double t0 = omp_get_wtime();
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i++) b[i] = a[i];
            double dt = omp_get_wtime() - t0;
            double gbps = (2.0 * n * sizeof(double)) / (dt * 1e9);
            if (gbps > best) best = gbps;
        }
        printf("%.2f\n", best);
        free(a); free(b);
        return 0;
    }
    """
    with tempfile.TemporaryDirectory() as td:
        cfile = pathlib.Path(td) / "stream.c"
        exe = pathlib.Path(td) / "stream"
        cfile.write_text(c_src)
        rc = subprocess.run(["gcc", "-O3", "-fopenmp", str(cfile), "-o", str(exe)], capture_output=True)
        if rc.returncode == 0:
            vcpus = max(1, int(detect_cgroup_vcpus()))
            out = {}
            for nt in sorted(set([1, min(8, vcpus), min(16, vcpus), vcpus])):
                env = {**os.environ, "OMP_NUM_THREADS": str(nt), "OMP_PROC_BIND": "close"}
                r = subprocess.run([str(exe), str(size_mb), str(repeats)], capture_output=True, text=True, env=env)
                if r.returncode == 0 and r.stdout.strip():
                    out[f"t{nt}_gbps"] = float(r.stdout.strip())
            return {"method": "omp_stream_copy", "results": out}

    # Python fallback (single-threaded memcpy lower bound)
    buf = bytearray(size_mb * 1024 * 1024)
    best = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = bytes(buf)
        dt = time.perf_counter() - t0
        best = max(best, (2.0 * len(buf)) / (dt * 1e9))
    return {"method": "python_copy_1t", "results": {"t1_gbps": round(best, 2)}}


def measure_disk_read_mbps(directory="/root", size_mb=512):
    """Measure uncached sequential read throughput on the model storage mount."""
    p = pathlib.Path(directory) / ".bench_disk_probe.bin"
    try:
        chunk = os.urandom(4 * 1024 * 1024)
        with open(p, "wb") as f:
            for _ in range(size_mb // 4):
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        evict_model_page_cache(p)
        t0 = time.perf_counter()
        total = 0
        with open(p, "rb") as f:
            while True:
                b = f.read(4 * 1024 * 1024)
                if not b:
                    break
                total += len(b)
        dt = max(time.perf_counter() - t0, 1e-6)
        return round((total / (1024 * 1024)) / dt, 1)
    except Exception as e:
        return f"error: {e}"
    finally:
        p.unlink(missing_ok=True)


def probe_host_hardware(out_path=None, disk_dir="/root", run_bw=True):
    """Collect full GPU, PCIe, CPU, RAM, and disk profile for fair home-lab comparison."""
    profile = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "kernel": platform.release(),
        "os_cpus": os.cpu_count(),
        "cgroup_vcpus": detect_cgroup_vcpus(),
        "cgroup_ram_gib": detect_cgroup_ram_gib(),
        "host_mem": host_mem_snapshot(),
        "gpus": [],
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        for line in out.splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 10:
                profile["gpus"].append(
                    {
                        "index": int(cols[0]),
                        "name": cols[1],
                        "driver": cols[2],
                        "vram_total_mib": _fval(cols[3]),
                        "power_limit_w": _fval(cols[4]),
                        "pcie_gen_cur": cols[5],
                        "pcie_width_cur": cols[6],
                        "pcie_gen_max": cols[7],
                        "pcie_width_max": cols[8],
                        "compute_cap": cols[9],
                    }
                )
    except Exception as e:
        profile["gpu_error"] = str(e)

    try:
        lscpu = subprocess.check_output(["lscpu"], text=True, timeout=5)
        for line in lscpu.splitlines():
            if line.startswith("Model name:"):
                profile["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    try:
        nvcc = subprocess.check_output(["nvcc", "--version"], text=True, timeout=5)
        for line in nvcc.splitlines():
            if "release" in line:
                profile["nvcc"] = line.strip()
                break
    except Exception:
        pass

    if run_bw:
        profile["ram_bandwidth"] = measure_ram_bandwidth_gbps()
        profile["disk_seq_read_mbps"] = measure_disk_read_mbps(disk_dir)

    if out_path:
        pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out_path).write_text(json.dumps(profile, indent=2))
    return profile


if __name__ == "__main__":
    import sys

    dest = sys.argv[1] if len(sys.argv) > 1 else None
    p = probe_host_hardware(out_path=dest, disk_dir="/tmp")
    print(json.dumps(p, indent=2))
