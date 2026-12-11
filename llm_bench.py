#!/usr/bin/env python3
"""
LLM Benchmark Script for llama.cpp Vulkan Backend REST API
Tests prompt processing (prefill) and text generation (decode) speeds
across different token counts on Windows Intel GPU.

Usage:
    1. Start llama-server with Vulkan backend:

       MTP (Multi-Token Prediction):
         llama-server.exe -m model_mtp.gguf -ngl 999 -c 66560 -rea off -fa on -np 1 --spec-type draft-mtp --spec-draft-n-max 3

       No MTP:
         llama-server.exe -m model_mtp.gguf -ngl 999 -c 66560 -rea off -fa on -np 1

       Concurrent benchmark (parallel=4 example,无--kv-unified效果似乎好一些, 单路上下文17k*4并发=68k上下文, 4线程并发测试时每路上下文仍然保持17k，避免单路过大导致OOM):
         llama-server.exe -m model.gguf -ngl 999 -c 69632 -rea off -fa on -np 4


    2. (Recommended) Download a corpus for accurate MTP benchmarking:

       HumanEval (code, higher acceptance rate — recommended):
         Invoke-WebRequest -Uri "https://huggingface.co/datasets/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet" -OutFile "humaneval_test.parquet"

       SWE-bench (code + patches, larger):
         Invoke-WebRequest -Uri "https://huggingface.co/datasets/princeton-nlp/SWE-bench/resolve/main/data/test-00000-of-00001.parquet" -OutFile "swebench_test.parquet"
         Invoke-WebRequest -Uri "https://hf-mirror.com/datasets/princeton-nlp/SWE-bench/resolve/main/data/test-00000-of-00001.parquet" -OutFile "swebench_test.parquet"

         
       WikiText-103 (natural language, lower acceptance rate):
         Invoke-WebRequest -Uri "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet" -OutFile "wikitext103_test.parquet"

       Requires: pip install pyarrow

    3. Run benchmark:
       python llm_bench.py --corpus swebench_test.parquet
       python llm_bench.py --corpus swebench_test.parquet --repeat 3
       python llm_bench.py --corpus humaneval_test.parquet --pairs 1k:1k 1k:64k 64k:1k
       python llm_bench.py --url http://127.0.0.1:8080
       python llm_bench.py --pairs 1024:1024 1024:4096 4096:1024
       python llm_bench.py --corpus swebench_test.parquet --save-prompts ./prompts
       python llm_bench.py -c swebench_test.parquet -r 3 -s ./prompts -o B70_benchmark
       python llm_bench.py -c swebench_test.parquet -r 3 -s ./prompts -o B70_benchmark --spec-type draft-mtp --spec-draft-n-max 3

    4. Concurrent benchmark (测试并发吞吐，注意！！np = -j = warmup并发数):
       # 先以串行模式跑基线，再以并发2、4测试
       python llm_bench.py --pairs 1k:512 --concurrent 2 4
       python llm_bench.py --corpus humaneval_test.parquet --pairs 1k:512 --concurrent 2 4 8
       # 仅跑并发测试（跳过串行，将 DEFAULT_TEST_PAIRS 清空后使用 --pairs）
       python llm_bench.py --pairs 1k:512 --concurrent 4 -o B70_concurrent
       python llm_bench.py -c swebench_test.parquet -r 3 -s ./prompts -o B70_benchmark -j 1 2 4 --concurrent-only
"""

import argparse
import csv
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

try:
    import requests
except ImportError:
    print("ERROR: 'requests' library is required. Install with: pip install requests")
    sys.exit(1)


def _http(method: str, url: str, **kwargs) -> requests.Response:
    """Like requests.<method>, but ignores HTTP(S)_PROXY and the Windows system proxy.

    A system proxy (e.g. Clash / corporate proxy) otherwise intercepts requests to
    the local server, returning errors or buffering the SSE stream.
    """
    with requests.Session() as session:
        session.trust_env = False
        return session.request(method, url, **kwargs)


def http_get(url: str, **kwargs) -> requests.Response:
    return _http("GET", url, **kwargs)


def http_post(url: str, **kwargs) -> requests.Response:
    return _http("POST", url, **kwargs)


# Default (input_tokens, output_tokens) test pairs
DEFAULT_TEST_PAIRS = [
    # (1024,  1024),    # 1K in,  1K out
    # (1024,  4096),    # 1K in,  4K out
    # (1024,  8192),    # 1K in,  8K out
    # (1024,  16384),   # 1K in,  16K out
    # (1024,  32768),   # 1K in,  32K out
    # (1024,  65536),   # 1K in,  64K out
    # # (1024,  131072),  # 1K in,  128K out
    # # (1024,  261120),  # 1K in,  255K out
    # (1024,  1024),    # 1K in,  1K out
    # (4096,  1024),    # 4K in,  1K out
    # (8192,  1024),    # 8K in,  1K out
    # (16384, 1024),    # 16K in, 1K out
    # (32768, 1024),    # 32K in, 1K out
    # (65536, 1024),    # 64K in, 1K out
    # # (131072, 1024),   # 128K in, 1K out
    # # (261120, 1024),   # 255K in, 1K out
    # (1024,  1024),    # 1K in,  1K out
    (1024,   512),    # 1K in,  512 out
    # (2048,   512),    # 2K in,  512 out
    # (4096,   512),    # 4K in,  512 out
    # (8192,   512),    # 8K in,  512 out
    # (16384,  512),    # 16K in, 512 out
    # (32768,  512),    # 32K in, 512 out
    # (65536,  512),    # 64K in, 512 out
    # (98304,  512),    # 96K in, 512 out
    # (131072, 512),    # 128K in, 512 out
    (1024,   512),    # 1K in,  512 out
]

DEFAULT_SERVER_URL = "http://127.0.0.1:8080"

IS_WINDOWS = platform.system() == "Windows"
# CREATE_NO_WINDOW (0x08000000) suppresses the console window on Windows.
# On Linux/macOS the flag is not supported; use an empty dict instead.
# Hidden console; stderr dropped because optional probes (e.g. perf counters missing on
# some Windows builds) would otherwise print PowerShell errors into the bench log.
_WIN_FLAGS: dict = ({"creationflags": 0x08000000, "stderr": subprocess.DEVNULL}
                    if IS_WINDOWS else {})


# ---------------------------------------------------------------------------
# Linux-specific system info helpers (Intel GPU via xpu-smi)
# ---------------------------------------------------------------------------

def _xpu_smi_parse_table(output: str) -> dict:
    """Parse an xpu-smi table (| Key | Value | rows) into a plain dict.

    Multi-line keys (where the second row continues the first) are joined
    with a space so callers can look up the full key string.
    """
    import re as _re
    result: dict = {}
    last_key = ""
    for line in output.splitlines():
        m = _re.match(r'\|\s*(.*?)\s*\|\s*(.*?)\s*\|$', line)
        if m:
            key, val = m.group(1).strip(), m.group(2).strip()
        else:
            # newer xpu-smi prints plain "Metric<2+ spaces>Value" rows
            parts = _re.split(r'\s{2,}', line.strip(), maxsplit=1)
            if len(parts) < 2:
                continue
            key, val = parts
        # Skip table header / device-id rows
        if not key or key in ("Device ID", "Metric"):
            continue
        if val == "" and key:
            # Continuation of previous key (xpu-smi wraps long key names)
            last_key = (last_key + " " + key).strip() if last_key else key
            continue
        full_key = (last_key + " " + key).strip() if last_key and not key.startswith("|") else key
        last_key = ""
        result[full_key] = val
    return result


def _xpu_smi_run(*args: str, timeout: int = 30) -> str:
    """stdout of ``xpu-smi <args>``; kept even when xpu-smi exits non-zero."""
    try:
        return subprocess.run(["xpu-smi", *args], capture_output=True, text=True,
                              timeout=timeout).stdout
    except Exception:
        return ""


def _xpu_smi_stats(device_id: int) -> dict:
    """Run ``xpu-smi stats -d <id>`` and return parsed key/value dict."""
    return _xpu_smi_parse_table(_xpu_smi_run("stats", "-d", str(device_id)))


def _xpu_num(val: str) -> float:
    """Number from '22445' or 'Tile 0: avg: 22445, min: ...'; ValueError when absent."""
    m = re.search(r'avg:\s*([\d.]+)', val)
    return float(m.group(1) if m else val)


def _xpu_smi_discovery_json(device_id: int) -> dict:
    """``xpu-smi discovery -d <id> -j`` as a dict (stray non-JSON lines around it are ignored)."""
    out = _xpu_smi_run("discovery", "-d", str(device_id), "-j")
    try:
        return json.loads(out[out.index("{"):out.rindex("}") + 1])
    except ValueError:
        return {}


def _xpu_smi_total_from_discovery_mib(device_id: int) -> float:
    """Physical VRAM (MiB) from ``xpu-smi discovery -d <id> -j`` (works before the model is loaded)."""
    try:
        return round(float(_xpu_smi_discovery_json(device_id).get("memory_physical_size_byte") or 0) / 1048576)
    except (TypeError, ValueError):
        return 0.0


def _xpu_smi_get_devices() -> list:
    """Return list of ``(device_id, name, driver_version)`` tuples via ``xpu-smi discovery``."""
    import re as _re
    devices: list = []
    try:
        proc = subprocess.run(["xpu-smi", "discovery"], capture_output=True, text=True, timeout=60)
        out = proc.stdout
        current_id: int | None = None
        current_name = "Intel GPU"
        current_driver = "N/A"
        for line in out.splitlines():
            # A row starting with | <number> | is a new device block
            m_id = _re.match(r'\s*\|?\s*(\d+)\s*\|?\s*(?=\S)', line)
            if m_id:
                # Save previous device if any
                if current_id is not None:
                    devices.append((current_id, current_name, current_driver))
                current_id = int(m_id.group(1))
                current_name = "Intel GPU"
                current_driver = "N/A"
            if current_id is not None:
                m_name = _re.search(r'Device Name:\s*(.+)', line)
                if m_name:
                    current_name = m_name.group(1).strip()
                m_drv = _re.search(r'Driver Version:\s*(.+)', line)
                if m_drv:
                    current_driver = m_drv.group(1).strip()
        # Flush last device
        if current_id is not None:
            devices.append((current_id, current_name, current_driver))
        devices = [(i, n, d if d != "N/A" else str(_xpu_smi_discovery_json(i).get("driver_version") or "N/A"))
                   for i, n, d in devices]
        if not devices:
            print(f"  xpu-smi discovery returned no parsable device (exit={proc.returncode}).")
            print(f"    stderr: {proc.stderr.strip()[:300] or '-'}")
            print(f"    stdout: {out.strip()[:300] or '-'}")
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"  xpu-smi discovery failed: {e}")
    return devices


def _xpu_smi_overview() -> dict:
    """{device_id: (used_mib, total_mib)} from the table a bare ``xpu-smi`` prints (v2+); {} if absent."""
    res: dict = {}
    cur = None
    for line in _xpu_smi_run().splitlines():
        if "Processes:" in line:
            break
        m = re.match(r'\|\s*(\d+)\s{2,}\S.*\d{4}:[0-9a-f]{2}:[0-9a-f]{2}\.\d', line, re.I)
        if m:
            cur = int(m.group(1))
        m = re.search(r'(\d+)\s*MiB\s*/\s*(\d+)\s*MiB', line)
        if m and cur is not None:
            res[cur] = (float(m.group(1)), float(m.group(2)))
    return res


def _xpu_smi_vram_used_mib(device_id: int) -> float:
    """Return GPU Memory Used (MiB) for *device_id*: bare ``xpu-smi`` table, else ``xpu-smi stats``."""
    used = _xpu_smi_overview().get(device_id, (0.0, 0.0))[0]
    if used > 0:
        return used
    stats = _xpu_smi_stats(device_id)
    # Key may be "GPU Memory Used (MiB)" or split across lines
    for key, val in stats.items():
        if "GPU Memory Used" in key and "MiB" in key:
            try:
                return _xpu_num(val)
            except ValueError:
                pass
    return 0.0


def _xpu_smi_vram_total_mib(device_id: int) -> float:
    """Total VRAM (MiB): from ``xpu-smi discovery -j``, else estimated from used + util%."""
    total = _xpu_smi_total_from_discovery_mib(device_id)
    if total > 0:
        return total
    stats = _xpu_smi_stats(device_id)
    used_mib = 0.0
    util_pct = 0.0
    for key, val in stats.items():
        if "GPU Memory Used" in key and "MiB" in key:
            try:
                used_mib = _xpu_num(val)
            except ValueError:
                pass
        if "GPU Memory Util" in key and "%" in key:
            try:
                util_pct = _xpu_num(val)
            except ValueError:
                pass
    if used_mib > 0 and 0 < util_pct <= 100:
        return round(used_mib / (util_pct / 100.0))
    return 0.0


def _find_llama_server_pid() -> int | None:
    """Return the PID of the (most recently started) llama-server process, or None."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-n", "llama-server"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        ).strip()
        return int(out.splitlines()[0]) if out else None
    except Exception:
        return None


def _fdinfo_gpu_vram_used_mib(pid: int) -> float:
    """Sum this process's own GPU memory (MiB) from ``/proc/<pid>/fdinfo/*``.

    Fallback for when ``xpu-smi`` isn't installed. Reads the kernel's
    per-fd DRM memory accounting (``drm-total-*`` fields, i915/xe drivers),
    which — unlike xpu-smi — reports only *this* process's own allocations
    rather than whole-GPU usage across all processes. Only device-local (VRAM)
    regions are summed; system-memory regions (gtt/system) are excluded.
    """
    import re as _re
    fdinfo_dir = f"/proc/{pid}/fdinfo"
    try:
        fd_names = os.listdir(fdinfo_dir)
    except OSError:
        return 0.0

    seen_clients: set = set()
    total_kib = 0.0
    for fd_name in fd_names:
        try:
            with open(f"{fdinfo_dir}/{fd_name}", errors="replace") as f:
                content = f.read()
        except OSError:
            continue
        if "drm-driver:" not in content:
            continue  # not a DRM fd
        m_client = _re.search(r'drm-client-id:\s*(\d+)', content)
        m_pdev = _re.search(r'drm-pdev:\s*(\S+)', content)
        # Multiple fds (e.g. dup'd handles) can share the same client id;
        # only count each client once to avoid double-counting its memory.
        client_key = (m_pdev.group(1) if m_pdev else "",
                      m_client.group(1) if m_client else fd_name)
        if client_key in seen_clients:
            continue
        seen_clients.add(client_key)
        # xe: drm-total-vram0 (VRAM) vs drm-total-gtt (system RAM); i915: -local0 vs -system0.
        for m in _re.finditer(r'drm-total-(?:vram|local)\d*:\s*(\d+)\s*(KiB|MiB|GiB)?', content):
            total_kib += float(m.group(1)) * {"KiB": 1, "MiB": 1024, "GiB": 1048576}.get(m.group(2) or "KiB", 1)
    return round(total_kib / 1024, 1) if total_kib > 0 else 0.0


def _lspci_intel_gpu_name() -> str:
    """Best-effort Intel GPU name via ``lspci``, used when xpu-smi is unavailable."""
    import re as _re
    try:
        out = subprocess.check_output(
            ["lspci", "-nnmm"], text=True, timeout=10, stderr=subprocess.DEVNULL,
        )
    except Exception:
        return "Intel GPU"
    for line in out.splitlines():
        parts = _re.findall(r'"[^"]*"|\S+', line)
        if len(parts) < 4:
            continue
        cls, vendor, device = parts[1].strip('"'), parts[2].strip('"'), parts[3].strip('"')
        if (cls.startswith("VGA") or cls.startswith("Display")) and "Intel" in vendor:
            return device
    return "Intel GPU"


def _get_system_info_linux() -> dict:
    """Collect Intel GPU and system memory information on Linux via xpu-smi."""
    info = {
        "os": f"{platform.system()} {platform.version()}",
        "cpu": "Unknown",
        "system_ram_total_gb": 0,
        "system_ram_used_gb": 0,
        "gpus": [],
    }

    # --- CPU ---
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    if info["cpu"] == "Unknown":
        try:
            out = subprocess.check_output(
                ["lscpu"], text=True, timeout=10, stderr=subprocess.DEVNULL,
            ).strip()
            for line in out.splitlines():
                if line.startswith("Model name:"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass

    # --- System RAM (/proc/meminfo) ---
    try:
        mem: dict = {}
        with open("/proc/meminfo") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    try:
                        mem[k.strip()] = int(v.strip().split()[0])
                    except (ValueError, IndexError):
                        pass
        total_kb = mem.get("MemTotal", 0)
        avail_kb = mem.get("MemAvailable", 0)
        info["system_ram_total_gb"] = round(total_kb / 1048576, 2)
        info["system_ram_used_gb"] = round((total_kb - avail_kb) / 1048576, 2)
    except Exception:
        pass

    # --- Intel GPU via xpu-smi (fall back to /proc fdinfo if unavailable) ---
    print("  Detecting Intel GPU via xpu-smi...")
    devices = _xpu_smi_get_devices()
    if not devices:
        print("  xpu-smi not found (or returned no devices); falling back to "
              "/proc/<pid>/fdinfo for GPU memory tracking (usage only, no total capacity).")
        name = _lspci_intel_gpu_name()
        info["gpus"].append({
            "name": name,
            "vram_mb": 0,   # total capacity unknown without xpu-smi
            "driver_version": "N/A",
            "gpu_class": _detect_gpu_class(name),
            "_use_fdinfo": True,
        })
        return info
    for dev_id, name, driver in devices:
        vram_total_mib = _xpu_smi_vram_total_mib(dev_id)
        info["gpus"].append({
            "name": name,
            "vram_mb": round(vram_total_mib),   # MiB ≈ MB for display purposes
            "driver_version": driver,
            "gpu_class": _detect_gpu_class(name),
            "_xpu_device_id": dev_id,
        })

    return info


def _update_vram_usage_linux(sys_info: dict) -> None:
    """Collect current Intel GPU VRAM usage on Linux via xpu-smi (or /proc fdinfo fallback)."""
    if not sys_info.get("gpus"):
        return
    for gpu in sys_info["gpus"]:
        if gpu.get("_use_fdinfo"):
            pid = _find_llama_server_pid()
            used = _fdinfo_gpu_vram_used_mib(pid) if pid else 0.0
            if used > 0:
                gpu["vram_used_mb"] = used
            continue
        dev_id = gpu.get("_xpu_device_id", 0)
        used = _xpu_smi_vram_used_mib(dev_id)
        if used > 0:
            gpu["vram_used_mb"] = used
            # If total wasn't computed during discovery (util was 0), try again now
            if gpu.get("vram_mb", 0) == 0:
                total = _xpu_smi_vram_total_mib(dev_id)
                if total > 0:
                    gpu["vram_mb"] = round(total)


def vram_method_desc(sys_info: dict | None) -> str:
    """One-line description of how the reported GPU VRAM figure is measured."""
    if IS_WINDOWS:
        src = ("Windows 性能计数器 GPU Adapter Memory (Dedicated Usage; 集显无独立显存时用 Shared Usage)，"
               "取各物理 GPU 中的最大值（整卡占用，含其他进程）")
    elif sys_info and sys_info.get("gpus") and sys_info["gpus"][0].get("_use_fdinfo"):
        src = "/proc/<llama-server pid>/fdinfo 的 drm-total-vram*/local*（仅 llama-server 进程自身的显存，不含系统内存）"
    else:
        src = "xpu-smi 总览表 Memory-Usage（旧版用 xpu-smi stats 的 GPU Memory Used），整卡占用，含其他进程；多卡取最大值，不是求和"
    return f"{src}；取运行期间采样峰值"


def _get_memory_snapshot_linux(sys_info) -> dict:
    """Get RAM + Intel GPU VRAM snapshot on Linux via xpu-smi (or /proc fdinfo fallback)."""
    snapshot = {"system_ram_used_gb": 0.0, "gpu_vram_used_mb": 0.0}

    # RAM from /proc/meminfo
    try:
        mem: dict = {}
        with open("/proc/meminfo") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    try:
                        mem[k.strip()] = int(v.strip().split()[0])
                    except (ValueError, IndexError):
                        pass
        total_kb = mem.get("MemTotal", 0)
        avail_kb = mem.get("MemAvailable", 0)
        if total_kb:
            snapshot["system_ram_used_gb"] = round((total_kb - avail_kb) / 1048576, 2)
    except Exception:
        pass

    # GPU VRAM: use /proc fdinfo (this process only) if that's the active mode
    if sys_info and sys_info.get("gpus") and sys_info["gpus"][0].get("_use_fdinfo"):
        pid = _find_llama_server_pid()
        if pid:
            snapshot["gpu_vram_used_mb"] = _fdinfo_gpu_vram_used_mib(pid)
        return snapshot

    # Intel GPU VRAM via xpu-smi — use highest usage across all devices
    if sys_info and sys_info.get("gpus"):
        max_used = 0.0
        for gpu in sys_info["gpus"]:
            dev_id = gpu.get("_xpu_device_id", 0)
            used = _xpu_smi_vram_used_mib(dev_id)
            if used > max_used:
                max_used = used
        if max_used > 0:
            snapshot["gpu_vram_used_mb"] = max_used
    else:
        # Fallback: device 0
        used = _xpu_smi_vram_used_mib(0)
        if used > 0:
            snapshot["gpu_vram_used_mb"] = used

    return snapshot


# ---------------------------------------------------------------------------
# Windows system info
# ---------------------------------------------------------------------------

def get_system_info() -> dict:
    """Collect GPU and system memory information."""
    if not IS_WINDOWS:
        return _get_system_info_linux()
    info = {
        "os": f"{platform.system()} {platform.version()}",
        "cpu": "Unknown",
        "system_ram_total_gb": 0,
        "system_ram_used_gb": 0,
        "gpus": [],  # list of {name, vram_mb, driver_version, gpu_class}
    }

    # --- CPU name ---
    try:
        out = subprocess.check_output(
            ['powershell', '-NoProfile', '-Command',
             '(Get-CimInstance Win32_Processor).Name'],
            text=True, timeout=10, **_WIN_FLAGS,
        ).strip()
        if out:
            info["cpu"] = out
    except Exception:
        pass

    # --- System RAM ---
    try:
        out = subprocess.check_output(
            ['powershell', '-NoProfile', '-Command',
             '$os = Get-CimInstance Win32_OperatingSystem;'
             'Write-Output "$($os.TotalVisibleMemorySize) $($os.FreePhysicalMemory)"'],
            text=True, timeout=10, **_WIN_FLAGS,
        ).strip()
        parts = out.split()
        if len(parts) >= 2:
            total_kb = int(parts[0])
            free_kb = int(parts[1])
            info["system_ram_total_gb"] = round(total_kb / 1048576, 2)
            info["system_ram_used_gb"] = round((total_kb - free_kb) / 1048576, 2)
    except Exception:
        pass

    # --- Step 1: GPU names + drivers via WMI ---
    try:
        out = subprocess.check_output(
            ['powershell', '-NoProfile', '-Command',
             'Get-CimInstance Win32_VideoController | '
             'ForEach-Object { "$($_.Name)|$($_.DriverVersion)|$($_.AdapterRAM)" }'],
            text=True, timeout=10, **_WIN_FLAGS,
        ).strip()
        for line in out.splitlines():
            parts = line.split("|")
            if len(parts) >= 2:
                name = parts[0].strip()
                if _is_virtual_gpu(name):
                    continue
                adapter_ram_mb = 0
                if len(parts) >= 3:
                    try:
                        ar = int(parts[2].strip())
                        if ar > 0:
                            adapter_ram_mb = ar // (1024 * 1024)
                    except (ValueError, TypeError):
                        pass
                info["gpus"].append({
                    "name": name,
                    "vram_mb": 0,
                    "_adapter_ram_mb": adapter_ram_mb,
                    "driver_version": parts[1].strip(),
                    "gpu_class": _detect_gpu_class(name),
                })
    except Exception as e:
        print(f"  Warning: GPU WMI query failed: {e}")

    # --- Step 2: Total VRAM ---
    # Note: VRAM *usage* is collected separately after warmup inference
    # via update_vram_usage() to capture actual model memory consumption.
    #
    # Try fast registry approach first (~1s), fall back to slow vulkaninfo (~30s+).
    vram_found = False
    if info["gpus"]:
        # Fast path: Windows registry qwMemorySize (REG_QWORD, bypasses 4GB WMI cap)
        # Also tries MemorySize (REG_DWORD) as fallback for some Intel GPUs.
        print("  Detecting GPU VRAM via registry...")
        try:
            # run() not check_output(): unreadable subkeys make PowerShell exit 1 even
            # though the lines we need were printed.
            out = subprocess.run(
                ['powershell', '-NoProfile', '-Command',
                 "$base = 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class"
                 "\\{4d36e968-e325-11ce-bfc1-08002be10318}';"
                 "Get-ChildItem $base -EA SilentlyContinue | ForEach-Object {"
                 "  $p = Get-ItemProperty $_.PSPath -EA SilentlyContinue;"
                 "  $n = $p.DriverDesc;"
                 "  $m = $p.'HardwareInformation.qwMemorySize';"
                 "  if ($m -is [byte[]]) {"
                 "    if ($m.Length -ge 8) { $m = [BitConverter]::ToInt64($m,0) }"
                 "    elseif ($m.Length -ge 4) { $m = [BitConverter]::ToUInt32($m,0) }"
                 "  };"
                 "  if (-not $m -or $m -le 0) {"
                 "    $m = $p.'HardwareInformation.MemorySize';"
                 "    if ($m -is [byte[]]) {"
                 "      if ($m.Length -ge 8) { $m = [BitConverter]::ToInt64($m,0) }"
                 "      elseif ($m.Length -ge 4) { $m = [BitConverter]::ToUInt32($m,0) }"
                 "    }"
                 "  };"
                 "  if ($n -and $m -and $m -gt 0) { \"$n|$m\" }"
                 "}"],
                stdout=subprocess.PIPE, text=True, timeout=10, **_WIN_FLAGS,
            ).stdout.strip()
            for line in out.splitlines():
                parts = line.split("|")
                if len(parts) >= 2:
                    reg_name = parts[0].strip()
                    try:
                        reg_bytes = int(parts[1].strip())
                    except (ValueError, TypeError):
                        continue
                    if reg_bytes > 0:
                        reg_mb = reg_bytes // (1024 * 1024)
                        # Match to existing GPU entry
                        matched = _match_gpu(info["gpus"], reg_name)
                        if matched:
                            matched["vram_mb"] = reg_mb
                            vram_found = True
        except Exception:
            pass

    # Fast fallback: GPU Local Adapter Memory performance counter
    # (~1s vs vulkaninfo's 30-120s)
    if info["gpus"] and not vram_found:
        try:
            import re as _re

            def _query_budget(counter_path: str) -> dict:
                budget = {}
                try:
                    raw = subprocess.check_output(
                        ['powershell', '-NoProfile', '-Command',
                         f"(Get-Counter '{counter_path}'"
                         ").CounterSamples | "
                         "ForEach-Object { \"$($_.InstanceName)|$($_.CookedValue)\" }"],
                        text=True, timeout=10, **_WIN_FLAGS,
                    ).strip()
                except Exception:
                    return budget
                for ln in raw.splitlines():
                    p = ln.split("|")
                    if len(p) >= 2:
                        inst = p[0].strip()
                        try:
                            v = float(p[1].strip())
                        except (ValueError, TypeError):
                            continue
                        mm = _re.search(r'phys_(\d+)', inst)
                        if mm:
                            ix = int(mm.group(1))
                            if ix not in budget or v > budget[ix]:
                                budget[ix] = v
                return budget

            # Try dedicated (local) budget first
            budget_by_phys = _query_budget(
                '\\GPU Local Adapter Memory(*)\\Local Budget')
            max_budget = max(budget_by_phys.values(), default=0)

            # iGPU has no dedicated VRAM; try shared (non-local) budget
            if max_budget == 0:
                shared_budget = _query_budget(
                    '\\GPU Non Local Adapter Memory(*)\\Non-Local Budget')
                if shared_budget and max(shared_budget.values(), default=0) > 0:
                    budget_by_phys = shared_budget

            # Assign budgets: sort descending, assign largest to inference GPU
            if budget_by_phys:
                sorted_budgets = sorted(budget_by_phys.values(), reverse=True)
                inf_idx = _find_inference_gpu_index(info["gpus"])
                if sorted_budgets and sorted_budgets[0] > 0:
                    info["gpus"][inf_idx]["vram_mb"] = round(
                        sorted_budgets[0] / (1024 * 1024))
                    vram_found = True
                # Assign remaining budgets to other GPUs
                other_idxs = [i for i in range(len(info["gpus"])) if i != inf_idx]
                for i, budget in enumerate(sorted_budgets[1:]):
                    if i < len(other_idxs) and budget > 0:
                        info["gpus"][other_idxs[i]]["vram_mb"] = round(
                            budget / (1024 * 1024))
        except Exception:
            pass

    # Last resort: WMI AdapterRAM (uint32, capped at ~4 GB but better than 0)
    for gpu in info["gpus"]:
        ar = gpu.pop("_adapter_ram_mb", 0)
        if gpu["vram_mb"] == 0 and ar > 0:
            gpu["vram_mb"] = ar
            print(f"  VRAM (WMI fallback): {gpu['name']} = {ar} MB")

    return info


def _query_gpu_usage(counter_name: str) -> dict:
    """Query a GPU Adapter Memory performance counter, return {phys_idx: max_bytes}."""
    import re as _re
    usage_by_phys: dict[int, float] = {}
    try:
        out = subprocess.check_output(
            ['powershell', '-NoProfile', '-Command',
             f"(Get-Counter '\\GPU Adapter Memory(*)\\{counter_name}'"
             ").CounterSamples | "
             "ForEach-Object { \"$($_.InstanceName)|$($_.CookedValue)\" }"],
            text=True, timeout=10, **_WIN_FLAGS,
        ).strip()
        for line in out.splitlines():
            parts = line.split("|")
            if len(parts) >= 2:
                instance = parts[0].strip()
                try:
                    val = float(parts[1].strip())
                except (ValueError, TypeError):
                    continue
                m = _re.search(r'phys_(\d+)', instance)
                if m:
                    idx = int(m.group(1))
                    if idx not in usage_by_phys or val > usage_by_phys[idx]:
                        usage_by_phys[idx] = val
    except Exception:
        pass
    return usage_by_phys


def update_vram_usage(sys_info: dict) -> None:
    """Collect current GPU VRAM usage.

    On Linux uses xpu-smi for Intel GPUs.
    On Windows uses Get-Counter performance counters.
    """
    if not IS_WINDOWS:
        _update_vram_usage_linux(sys_info)
        return
    if not sys_info.get("gpus"):
        return
    try:
        usage_by_phys = _query_gpu_usage('Dedicated Usage')

        # For iGPU-only systems dedicated usage is 0; use shared usage instead.
        # Do NOT fall back for discrete GPUs — shared usage includes all system
        # shared GPU memory and gives misleading multi-GB values.
        max_dedicated = max(usage_by_phys.values(), default=0)
        if max_dedicated == 0:
            inf_idx = _find_inference_gpu_index(sys_info["gpus"])
            if sys_info["gpus"][inf_idx].get("gpu_class") != "独显":
                shared = _query_gpu_usage('Shared Usage')
                if shared:
                    usage_by_phys = shared

        # Assign highest VRAM usage to the inference (discrete) GPU.
        # perf counter phys_N indices may not match WMI GPU order.
        if usage_by_phys:
            sorted_usage = sorted(usage_by_phys.values(), reverse=True)
            inf_idx = _find_inference_gpu_index(sys_info["gpus"])
            if sorted_usage[0] > 0:
                sys_info["gpus"][inf_idx]["vram_used_mb"] = round(
                    sorted_usage[0] / (1024 * 1024), 1)
            other_idxs = [i for i in range(len(sys_info["gpus"])) if i != inf_idx]
            for i, val in enumerate(sorted_usage[1:]):
                if i < len(other_idxs) and val > 0:
                    sys_info["gpus"][other_idxs[i]]["vram_used_mb"] = round(
                        val / (1024 * 1024), 1)

        # Sanity: if VRAM used exceeds detected total, the total was wrong
        # (e.g. WMI uint32 overflow).  Re-query budget counters — they may
        # now report values after the GPU started using memory post-warmup.
        import re as _re2
        needs_budget = any(
            g.get("vram_used_mb", 0) > 0 and g.get("vram_used_mb", 0) > g.get("vram_mb", 0)
            for g in sys_info["gpus"]
        )
        if needs_budget:
            budget_mb = 0
            for ctr in [
                '\\GPU Local Adapter Memory(*)\\Local Budget',
                '\\GPU Non Local Adapter Memory(*)\\Non-Local Budget',
            ]:
                try:
                    raw = subprocess.check_output(
                        ['powershell', '-NoProfile', '-Command',
                         f"(Get-Counter '{ctr}'"
                         ").CounterSamples | "
                         "ForEach-Object { \"$($_.InstanceName)|$($_.CookedValue)\" }"],
                        text=True, timeout=10, **_WIN_FLAGS,
                    ).strip()
                    for ln in raw.splitlines():
                        p = ln.split("|")
                        if len(p) >= 2:
                            try:
                                v = float(p[1].strip())
                                mb = round(v / (1024 * 1024))
                                if mb > budget_mb:
                                    budget_mb = mb
                            except (ValueError, TypeError):
                                continue
                except Exception:
                    pass
                if budget_mb > 0:
                    break
            for gpu in sys_info["gpus"]:
                used = gpu.get("vram_used_mb", 0)
                if used > 0 and used > gpu.get("vram_mb", 0):
                    gpu["vram_mb"] = budget_mb if budget_mb > 0 else round(used)
    except Exception as e:
        print(f"  Warning: GPU VRAM usage query failed: {e}")


def get_memory_snapshot(sys_info: dict | None = None) -> dict:
    """Get a snapshot of current system RAM and GPU VRAM usage.

    Returns a dict with 'system_ram_used_gb' and 'gpu_vram_used_mb' (first GPU).
    On Linux uses xpu-smi for Intel GPU VRAM. On Windows uses Get-Counter.
    """
    if not IS_WINDOWS:
        return _get_memory_snapshot_linux(sys_info)

    snapshot = {"system_ram_used_gb": 0.0, "gpu_vram_used_mb": 0.0}

    # System RAM
    try:
        out = subprocess.check_output(
            ['powershell', '-NoProfile', '-Command',
             '$os = Get-CimInstance Win32_OperatingSystem;'
             'Write-Output "$($os.TotalVisibleMemorySize) $($os.FreePhysicalMemory)"'],
            text=True, timeout=10, **_WIN_FLAGS,
        ).strip()
        parts = out.split()
        if len(parts) >= 2:
            total_kb = int(parts[0])
            free_kb = int(parts[1])
            snapshot["system_ram_used_gb"] = round((total_kb - free_kb) / 1048576, 2)
    except Exception:
        pass

    # GPU VRAM — use max usage across all physical GPUs
    # (inference GPU always has highest VRAM usage; phys_N indices
    #  may not match WMI GPU order so we take the max)
    try:
        usage_by_phys = _query_gpu_usage('Dedicated Usage')
        max_dedicated = max(usage_by_phys.values(), default=0)
        # iGPU uses shared memory; fall back when dedicated is 0.
        # Do NOT fall back for discrete GPUs (shared usage is misleading).
        if max_dedicated == 0:
            use_shared = True
            if sys_info and sys_info.get("gpus"):
                inf_idx = _find_inference_gpu_index(sys_info["gpus"])
                if sys_info["gpus"][inf_idx].get("gpu_class") == "独显":
                    use_shared = False
            if use_shared:
                shared = _query_gpu_usage('Shared Usage')
                if shared:
                    usage_by_phys = shared
        if usage_by_phys:
            max_usage = max(usage_by_phys.values())
            if max_usage > 0:
                snapshot["gpu_vram_used_mb"] = round(
                    max_usage / (1024 * 1024), 1)
    except Exception:
        pass

    return snapshot


class PeakMemoryMonitor:
    """Background thread that polls get_memory_snapshot() periodically and tracks peak values.

    Captures peak RAM and GPU VRAM usage *during* inference rather than a
    single post-inference snapshot (which can miss the true peak if the driver
    releases KV-cache memory immediately after the request completes, or if the
    OS reclaims buffers during a long run).

    Performance impact:
      - Linux  : /proc/meminfo is a kernel pseudo-file read (µs); xpu-smi is a
                 fast subprocess (~100ms). With the default 2s interval the CPU
                 overhead is negligible and GPU throughput (TPS) is unaffected.
      - Windows: each sample spawns 1-2 powershell.exe processes (~200-600ms).
                 With the default 5s interval that is ~4-12% of the interval,
                 but since inference is GPU-bound the PowerShell work runs on
                 idle CPU cores and does NOT affect GPU throughput or TPS.
    """

    def __init__(self, sys_info: dict, interval_s: float | None = None):
        self._sys_info = sys_info
        # Longer interval on Windows to amortise PowerShell subprocess cost.
        self._interval_s = (5.0 if IS_WINDOWS else 2.0) if interval_s is None else interval_s
        self._peak_ram_gb = 0.0
        self._peak_vram_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "PeakMemoryMonitor":
        self._stop.clear()
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self._interval_s + 5)

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            try:
                snap = get_memory_snapshot(self._sys_info)
                ram = snap.get("system_ram_used_gb", 0.0)
                vram = snap.get("gpu_vram_used_mb", 0.0)
                if ram > self._peak_ram_gb:
                    self._peak_ram_gb = ram
                if vram > self._peak_vram_mb:
                    self._peak_vram_mb = vram
            except Exception:
                pass

    def peak_with_final(self, final_snap: dict) -> tuple:
        """Return (peak_ram_gb, peak_vram_mb) as max of background samples and final snapshot."""
        ram  = max(self._peak_ram_gb,  final_snap.get("system_ram_used_gb", 0.0))
        vram = max(self._peak_vram_mb, final_snap.get("gpu_vram_used_mb",   0.0))
        return ram, vram


# Keywords that identify virtual / software display adapters (case-insensitive).
_VIRTUAL_GPU_KEYWORDS = [
    "virtual display",
    "virtual adapter",
    "remote display",
    "indirect display",
    "microsoft basic display",
    "microsoft remote display",
    "parsec",
    "todesk",
    "sudomaker",
    "teamviewer",
    "anydesk",
    "sunshine",
    "iddd",
]


def _is_virtual_gpu(name: str) -> bool:
    """Return True if the GPU name looks like a virtual/software display adapter."""
    name_lower = name.lower()
    return any(kw in name_lower for kw in _VIRTUAL_GPU_KEYWORDS)


def _find_inference_gpu_index(gpus: list) -> int:
    """Find the index of the GPU most likely used for inference.

    Prefers the discrete GPU (独显) with highest VRAM usage, then the first
    discrete GPU, then the GPU with highest VRAM usage, then index 0.
    """
    if not gpus:
        return 0
    best_idx = 0
    best_score = -1
    for i, g in enumerate(gpus):
        score = 0
        if g.get("gpu_class") == "独显":
            score += 100000
        score += g.get("vram_used_mb", 0)
        score += g.get("vram_mb", 0) / 1024  # slight bonus for known VRAM
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def _detect_gpu_class(name: str) -> str:
    """Detect if a GPU is discrete (独显) or integrated (集显) from its name."""
    import re as _re
    name_lower = name.lower()
    # Intel Arc GPUs classification:
    #   Integrated: 140V/130T (V/T suffix), B390 (B + 3-digit, Arrow Lake-S)
    #   Discrete:   A380/A770 (A-series), B570/B580 (B + 5xx/7xx)
    if "arc" in name_lower:
        # Integrated Arc: model number followed by V or T (e.g. "140V", "130T")
        if _re.search(r'\d+[vt]\b', name_lower):
            return "集显"
        # B-series: B3xx (e.g. B390) = integrated, B5xx/B7xx = discrete
        m_b = _re.search(r'b(\d)\d{2}\b', name_lower)
        if m_b:
            series = int(m_b.group(1))
            if series <= 3:
                return "集显"
            return "独显"
        return "独显"
    # Intel integrated GPUs
    if any(kw in name_lower for kw in ["uhd", "iris", "hd graphics", "xe"]):
        return "集显"
    # NVIDIA / AMD are typically discrete
    if any(kw in name_lower for kw in ["geforce", "rtx", "gtx", "quadro", "tesla",
                                        "radeon", "rx ", "firepro", "instinct"]):
        return "独显"
    # AMD APU integrated
    if "vega" in name_lower and "radeon" not in name_lower:
        return "集显"
    return "未知"


def _match_gpu(gpus: list, vulkan_name: str) -> dict | None:
    """Match a Vulkan device name to a WMI GPU entry.

    Uses exact match first, then substring containment, to avoid
    false positives like 'Intel(R) Graphics' matching
    'Intel(R) Arc(TM) Pro B70 Graphics'.
    """
    # Exact match
    for gpu in gpus:
        if gpu["name"] == vulkan_name:
            return gpu
    # Vulkan name contains GPU name (e.g. both are "Intel(R) Graphics")
    for gpu in gpus:
        if gpu["name"] in vulkan_name:
            return gpu
    # GPU name contains Vulkan name
    for gpu in gpus:
        if vulkan_name in gpu["name"]:
            return gpu
    return None


def format_system_info(sys_info: dict) -> str:
    """Format system info as a human-readable string."""
    lines = [
        f"OS     : {sys_info['os']}",
        f"CPU    : {sys_info['cpu']}",
        f"RAM    : {sys_info['system_ram_total_gb']:.1f} GB total, "
        f"{sys_info['system_ram_used_gb']:.1f} GB used",
    ]
    for i, gpu in enumerate(sys_info.get("gpus", [])):
        vram_str = f"{gpu['vram_mb']} MB ({gpu['vram_mb'] / 1024:.1f} GB)" if gpu['vram_mb'] > 0 else "N/A"
        vram_used = gpu.get('vram_used_mb', 0)
        vram_used_str = f" | Used: {vram_used:.0f} MB ({vram_used / 1024:.1f} GB)" if vram_used > 0 else ""
        vk = gpu.get('vulkan_device', '')
        vk_str = f" [Vulkan: {vk}]" if vk else ""
        lines.append(
            f"GPU {i} : {gpu['name']} | VRAM: {vram_str}{vram_used_str} | "
            f"Driver: {gpu['driver_version']}{vk_str}"
        )
    if not sys_info.get("gpus"):
        lines.append("GPU    : Not detected")
    return "\n".join(lines)


def check_server_health(base_url: str) -> bool:
    """Check if the llama.cpp server is running and healthy."""
    try:
        resp = http_get(f"{base_url}/health", timeout=10)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def get_model_info(base_url: str) -> dict:
    """Get model information from the server."""
    import re as _re
    info = {}
    try:
        resp = http_get(f"{base_url}/props", timeout=10)
        if resp.status_code == 200:
            info = resp.json()
    except Exception:
        pass

    # Parse build_info string from /props
    # Formats: "b8901-8635e221c" or "b1234 (5d14e5d19)"
    build_info_str = info.get("build_info", "")
    if build_info_str and "build_number" not in info:
        m = _re.search(r'b(\d+)[\s\-\(]+([0-9a-f]+)', build_info_str)
        if m:
            info["build_number"] = int(m.group(1))
            info["build_commit"] = m.group(2)

    if "build_number" not in info:
        # Fallback: Server HTTP header (e.g. "llama.cpp/b1234")
        try:
            resp = http_get(f"{base_url}/health", timeout=10)
            server_hdr = resp.headers.get("Server", "")
            if "llama" in server_hdr.lower():
                info["server_header"] = server_hdr
                m = _re.search(r'b(\d+)', server_hdr)
                if m:
                    info["build_number"] = int(m.group(1))
        except Exception:
            pass

        if "build_number" not in info and not info.get("server_header"):
            # Fallback: Find running llama-server process and run --version
            try:
                if IS_WINDOWS:
                    out = subprocess.check_output(
                        ['powershell', '-NoProfile', '-Command',
                         "(Get-Process llama-server -ErrorAction SilentlyContinue"
                         " | Select-Object -First 1).Path"],
                        text=True, timeout=10, **_WIN_FLAGS,
                    ).strip()
                else:
                    out = subprocess.check_output(
                        ['sh', '-c', 'command -v llama-server 2>/dev/null || '
                         'pgrep -a llama-server 2>/dev/null | awk \'{print $2}\''],
                        text=True, timeout=10, stderr=subprocess.DEVNULL,
                    ).strip()
                if out and os.path.isfile(out):
                    ver_out = subprocess.check_output(
                        [out, '--version'],
                        text=True, timeout=10, **_WIN_FLAGS,
                        stderr=subprocess.STDOUT,
                    ).strip()
                    # Try multiple patterns:
                    # "version: 8797 (5d14e5d19)"
                    # "b8797 (5d14e5d19)"
                    # "llama-server version b8797 (5d14e5d19)"
                    m = _re.search(r'(?:version[:\s]*)?b?(\d{3,})\s*\(([0-9a-f]+)\)', ver_out)
                    if m:
                        info["build_number"] = int(m.group(1))
                        info["build_commit"] = m.group(2)
            except Exception:
                pass

    return info


def _format_llama_version(model_info: dict) -> str:
    """Extract llama.cpp version string from model_info."""
    build_num = model_info.get("build_number", "")
    build_commit = model_info.get("build_commit", "")
    ver = f"b{build_num}" if build_num else ""
    if build_commit:
        ver += f" ({build_commit[:8]})" if ver else build_commit[:8]
    if not ver:
        # Fallback: raw build_info string from /props
        ver = model_info.get("build_info", "")
    if not ver:
        # Fallback: Server header like "llama.cpp/b1234"
        ver = model_info.get("server_header", "")
    return ver or "Unknown"


def erase_slot(base_url: str, slot_id: int = 0) -> bool:
    """Erase the KV cache of a specific slot to ensure no cache reuse.

    This is critical for accurate benchmarking — similar to llama-cli which
    starts with a fresh KV cache for every run.

    Returns True on success, False on failure.  Prints a warning only on
    the FIRST failure so repeated 501 messages don't clutter the output.
    """
    try:
        resp = http_post(
            f"{base_url}/slots/{slot_id}?action=erase", timeout=60
        )
        if resp.status_code == 200:
            erase_slot._warned = False  # type: ignore[attr-defined]
            return True
        if not getattr(erase_slot, "_warned", False):
            print(f"  Warning: Slot erase returned HTTP {resp.status_code}: {resp.text[:200]}")
            if resp.status_code == 501:
                print("  Tip: restart llama-server with --slot-save-path /tmp/slots "
                      "to enable slot erasure between benchmark runs.")
            erase_slot._warned = True  # type: ignore[attr-defined]
        return False
    except Exception as e:
        if not getattr(erase_slot, "_warned", False):
            print(f"  Warning: Failed to erase slot {slot_id}: {e}")
            erase_slot._warned = True  # type: ignore[attr-defined]
        return False


def tokenize_text(base_url: str, text: str) -> list:
    """Tokenize text and return token IDs."""
    resp = http_post(
        f"{base_url}/tokenize",
        json={"content": text, "add_special": False},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["tokens"]


def detokenize_tokens(base_url: str, tokens: list) -> str:
    """Convert token IDs back to text via the server's /detokenize endpoint."""
    resp = http_post(
        f"{base_url}/detokenize",
        json={"tokens": tokens},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["content"]


def load_corpus_tokens(base_url: str, corpus_path: str) -> list:
    """Load a corpus file and return its token IDs.

    Supports two formats detected by file extension:
    - **.parquet** : Hugging Face Wikitext parquet files.  Reads the ``text``
      column and joins all rows.  Requires ``pyarrow`` (``pip install pyarrow``).
    - **any other extension** : treated as a UTF-8 plain-text file.

    Text is tokenized in 50 000-character chunks to avoid server timeouts.
    """
    print(f"  Loading corpus: {corpus_path}")

    if corpus_path.lower().endswith(".parquet"):
        try:
            import pyarrow.parquet as pq  # type: ignore
        except ImportError:
            print("  ERROR: pyarrow is required to read .parquet files.")
            print("         Install with:  pip install pyarrow")
            sys.exit(1)
        try:
            schema = pq.read_schema(corpus_path)
            col_names = schema.names
        except Exception as e:
            print(f"  ERROR: Cannot read parquet file: {e}")
            sys.exit(1)

        # Auto-detect dataset layout from column names.
        if "prompt" in col_names and "canonical_solution" in col_names:
            # HumanEval and similar code-challenge datasets
            print("  Detected HumanEval-style dataset (prompt + canonical_solution)")
            table = pq.read_table(corpus_path,
                                  columns=["prompt", "canonical_solution"])
            rows = [
                (p or "") + (s or "")
                for p, s in zip(
                    table.column("prompt").to_pylist(),
                    table.column("canonical_solution").to_pylist(),
                )
                if p or s
            ]
            text = "\n\n".join(rows)
        elif "problem_statement" in col_names and "patch" in col_names:
            # SWE-bench
            print("  Detected SWE-bench-style dataset (problem_statement + patch)")
            table = pq.read_table(corpus_path,
                                  columns=["problem_statement", "patch"])
            rows = [
                "\n".join(x for x in [p, s] if x)
                for p, s in zip(
                    table.column("problem_statement").to_pylist(),
                    table.column("patch").to_pylist(),
                )
                if p or s
            ]
            text = "\n\n".join(rows)
        elif "text" in col_names:
            # WikiText and similar plain-text datasets
            table = pq.read_table(corpus_path, columns=["text"])
            rows = table.column("text").to_pylist()
            text = "\n".join(r for r in rows if r)
        else:
            print(f"  ERROR: Unrecognized parquet schema. "
                  f"Available columns: {col_names}")
            sys.exit(1)
    else:
        try:
            with open(corpus_path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError as e:
            print(f"  ERROR: Cannot read corpus file: {e}")
            sys.exit(1)

    # Tokenize in ~50 000-character chunks to stay within server timeouts.
    CHUNK = 50_000
    tokens: list[int] = []
    for start in range(0, len(text), CHUNK):
        chunk = text[start:start + CHUNK]
        tokens.extend(tokenize_text(base_url, chunk))

    print(f"  Corpus loaded: {len(tokens):,} tokens from {len(text):,} characters")
    return tokens


# ---------------------------------------------------------------------------
# Built-in diverse passages (module-level so run_benchmark can use them as
# plain text, bypassing the tokenize→detokenize round-trip which corrupts
# byte-level BPE tokens for non-ASCII characters when sliced at arbitrary
# token boundaries).
# ---------------------------------------------------------------------------

_DIVERSE_PASSAGES = [
        # Science / physics
        "Quantum mechanics describes the physical properties of nature at the "
        "scale of atoms and subatomic particles. Unlike classical mechanics, "
        "quantum systems exist in superpositions of states until a measurement "
        "collapses the wave function to a definite outcome. The Heisenberg "
        "uncertainty principle establishes a fundamental limit on the precision "
        "with which complementary variables such as position and momentum can "
        "simultaneously be known. Entanglement allows pairs of particles to "
        "exhibit correlated behaviors regardless of the distance separating them, "
        "a phenomenon Einstein famously called 'spooky action at a distance'. ",

        # History / politics
        "The fall of the Roman Empire is one of the most studied events in "
        "Western history. Scholars debate whether internal decay, military "
        "pressure from barbarian confederacies, economic instability, or "
        "epidemic disease was the primary driver of Rome's decline. Edward "
        "Gibbon attributed the collapse partly to the rise of Christianity, "
        "while more recent historians emphasize the structural fragility of "
        "a state that spanned three continents and relied on perpetual "
        "territorial expansion to fund its legions. The Eastern Empire "
        "survived as Byzantium for nearly a thousand additional years. ",

        # Literature / philosophy
        "In the opening lines of Anna Karenina, Tolstoy observes that happy "
        "families are all alike but every unhappy family is unhappy in its own "
        "way. This aphorism encapsulates the novel's preoccupation with the "
        "particularity of suffering. Philosophers have long wrestled with "
        "whether moral universals exist or whether ethics is fundamentally "
        "contextual. Kant argued that rational beings must act according to "
        "maxims they could will to be universal laws, while Aristotle grounded "
        "ethics in the cultivation of virtues suited to human flourishing "
        "within a specific community and political context. ",

        # Biology / medicine
        "The human genome contains approximately three billion base pairs "
        "encoding around twenty thousand protein-coding genes. CRISPR-Cas9 "
        "has revolutionized genomic editing by allowing precise cuts at "
        "targeted DNA sequences, opening therapeutic possibilities for "
        "monogenic diseases such as sickle-cell anaemia and beta-thalassaemia. "
        "Off-target edits and delivery challenges remain active areas of "
        "research. Epigenetic mechanisms including DNA methylation and histone "
        "modification regulate gene expression without altering the underlying "
        "nucleotide sequence, demonstrating that genotype alone does not "
        "determine phenotype. ",

        # Economics / finance
        "Central banks use interest rates as the primary lever of monetary "
        "policy, raising them to cool inflationary pressure and cutting them "
        "to stimulate borrowing and investment during downturns. The Taylor "
        "rule provides a formulaic benchmark relating the policy rate to "
        "deviations of inflation from target and of output from potential. "
        "Critics argue that rules-based frameworks cannot anticipate all "
        "contingencies and that discretionary judgment remains indispensable. "
        "The 2008 financial crisis exposed the systemic risks embedded in "
        "complex mortgage-backed securities and prompted sweeping regulatory "
        "reforms aimed at increasing capital buffers and limiting leverage. ",

        # Computer science / algorithms
        "Sorting algorithms differ substantially in their asymptotic complexity "
        "and practical performance characteristics. Merge sort guarantees "
        "O(n log n) comparisons in the worst case but requires O(n) auxiliary "
        "space. Quicksort achieves O(n log n) expected time with O(log n) "
        "stack space but degrades to O(n²) on adversarial inputs unless "
        "randomized pivot selection or median-of-three partitioning is used. "
        "Timsort, the hybrid algorithm underlying Python's built-in sort, "
        "exploits natural runs in real-world data to achieve near-linear "
        "performance on partially sorted inputs while maintaining stability. ",

        # Climate / environment
        "Anthropogenic greenhouse gas emissions have increased the global mean "
        "surface temperature by approximately 1.1 degrees Celsius above the "
        "pre-industrial baseline. The Intergovernmental Panel on Climate Change "
        "projects that limiting warming to 1.5 degrees requires net-zero CO₂ "
        "emissions by around 2050 and substantial reductions in methane and "
        "nitrous oxide. Tipping points such as permafrost thaw, ice-sheet "
        "destabilization, and Amazon dieback could trigger self-reinforcing "
        "feedback loops that accelerate warming beyond what emissions reductions "
        "alone can arrest. Carbon capture and storage technologies remain "
        "costly and unproven at the scales required. ",

        # Mathematics / topology
        "A topological space is a set equipped with a collection of open subsets "
        "satisfying closure under arbitrary unions and finite intersections. "
        "Homeomorphisms are continuous bijections with continuous inverses that "
        "preserve topological properties such as connectedness and compactness. "
        "The Euler characteristic relates vertices, edges, and faces of a "
        "polyhedron by the formula V - E + F = 2 for convex solids. Poincaré "
        "conjectured that every simply connected closed three-manifold is "
        "homeomorphic to the three-sphere; Grigori Perelman proved this in 2003 "
        "using Ricci flow with surgery, declining both the Fields Medal and the "
        "Millennium Prize. ",

        # Astronomy / cosmology
        "The observable universe spans roughly 93 billion light-years in diameter "
        "and contains an estimated two trillion galaxies. Dark matter, inferred "
        "from gravitational lensing and galactic rotation curves, constitutes "
        "about 27 percent of the total energy density while ordinary baryonic "
        "matter accounts for only five percent. Dark energy, which drives the "
        "accelerating expansion of the universe, comprises the remaining 68 "
        "percent but its physical nature is unknown. Gravitational wave "
        "observatories have opened a new observational window, detecting mergers "
        "of black holes and neutron stars across cosmic distances. ",

        # Art / architecture
        "The Baroque period in European art and architecture flourished from the "
        "late sixteenth century through the early eighteenth century, "
        "characterized by dramatic use of light, elaborate ornamentation, and "
        "emotional intensity intended to inspire awe and reinforce the authority "
        "of the Catholic Church during the Counter-Reformation. Bernini's "
        "colonnade at St. Peter's Basilica exemplifies Baroque spatial ambition, "
        "drawing pilgrims into an embracing elliptical forecourt. In contrast, "
        "the Bauhaus movement of the twentieth century stripped ornament away "
        "entirely, subordinating form to function and unifying fine art with "
        "industrial craft production. ",
]

# Pre-join all passages into a single string for text-based prompting.
_DIVERSE_PASSAGES_JOINED: str = "".join(_DIVERSE_PASSAGES)


def _build_builtin_prompt_text(n_tokens: int) -> str:
    """Return passage text tiled to cover approximately *n_tokens* tokens.

    Uses a 5-chars-per-token estimate (safe for English; slight over-count
    means the server will evaluate slightly fewer tokens than requested,
    which is fine — actual count comes from ``tokens_evaluated`` in the
    response).
    """
    target_chars = max(n_tokens * 5, len(_DIVERSE_PASSAGES_JOINED))
    text = _DIVERSE_PASSAGES_JOINED
    while len(text) < target_chars:
        text += _DIVERSE_PASSAGES_JOINED
    return text[:target_chars]


def _sanitize_prompt_text(text: str) -> str:
    """Remove control characters that cause llama-server's tokenizer to fail.

    Keeps normal whitespace (space, tab, newline/CR).  Replaces everything
    in Unicode category 'C' (control / surrogate / private-use) and the
    Unicode replacement character U+FFFD with a plain space.
    """
    import unicodedata as _ud
    out = []
    for ch in text:
        if ch in (' ', '\t', '\n', '\r'):
            out.append(ch)
        elif ch == '\ufffd' or _ud.category(ch).startswith('C'):
            out.append(' ')
        else:
            out.append(ch)
    return ''.join(out)


def generate_prompt_tokens(base_url: str, count: int,
                           corpus_tokens: list | None = None) -> list:
    """Return a list of *count* token IDs suitable for benchmarking.

    When *corpus_tokens* is provided (loaded from a real text file), those
    tokens are used directly so the prompt reflects genuine natural-language
    distribution.  This is the most accurate mode for MTP benchmarking because
    the draft model's acceptance rate depends on how predictable real text is,
    not on artificially easy (repetitive) or artificially hard (random) input.

    When *corpus_tokens* is None, falls back to tokenizing the module-level
    diverse passages.  Note: ``run_benchmark`` no longer uses these IDs for
    built-in-passage mode — it sends text directly.  This function is still
    called by the corpus pre-generation path.
    """
    if corpus_tokens is not None:
        if len(corpus_tokens) >= count:
            return corpus_tokens[:count]
        # Corpus shorter than needed: tile it.
        needed = count - len(corpus_tokens)
        loops = needed // len(corpus_tokens) + 1
        print(f"  Warning: corpus ({len(corpus_tokens):,} tok) shorter than "
              f"requested {count:,} tok; tiling {loops + 1}\u00d7.")
        result = corpus_tokens * (loops + 1)
        return result[:count]

    # Tokenize the built-in diverse passages so callers that truly need
    # token IDs (e.g. corpus pre-generation) can get them.
    base_tokens: list[int] = []
    for passage in _DIVERSE_PASSAGES:
        base_tokens.extend(tokenize_text(base_url, passage))

    if len(base_tokens) == 0:
        raise RuntimeError("Failed to tokenize sample text")

    if count <= len(base_tokens):
        return base_tokens[:count]

    print(f"  Note: built-in passages ({len(base_tokens):,} tok) shorter than "
          f"{count:,} tok; tiling. Use --corpus for more accurate results.")
    result = []
    while len(result) < count:
        result.extend(base_tokens)
    return result[:count]


def run_benchmark(base_url: str, n_input: int, n_output: int, token_cache: dict,
                  corpus_tokens: list | None = None,
                  corpus_offset: int = 0,
                  save_prompt_path: str | None = None,
                  timeout_multiplier: float = 1.0) -> dict:
    """Run a combined benchmark with specified input and output token counts.

    Sends n_input tokens as prompt and generates n_output tokens.
    Measures both prefill (prompt processing) and generation (decode) speeds.
    Uses ignore_eos=True to ensure the model generates exactly the
    requested number of tokens without stopping early.

    When *corpus_tokens* is provided, *corpus_offset* selects the starting
    position in the corpus so that repeated runs use different input content,
    giving a more representative acceptance-rate average across diverse contexts.
    """
    print(f"  Preparing {n_input} input tokens...")

    prompt_text: str | None = None

    if corpus_tokens is not None:
        # Slice corpus at the requested offset (wrap-around if needed).
        total = len(corpus_tokens)
        start = corpus_offset % total if total > 0 else 0
        if start + n_input <= total:
            prompt_tokens = corpus_tokens[start:start + n_input]
        else:
            # Spans the wrap-around point; tile if corpus is shorter than n_input.
            part = corpus_tokens[start:]
            while len(part) < n_input:
                part = part + corpus_tokens
            prompt_tokens = part[:n_input]
    else:
        # No corpus: use built-in passage TEXT directly.
        # We deliberately avoid the tokenize→detokenize round-trip here:
        # byte-level BPE models (Qwen, DeepSeek, etc.) represent non-ASCII
        # characters as individual byte tokens.  Slicing the token array at
        # an arbitrary position splits multi-byte UTF-8 sequences; detokenizing
        # the truncated list produces invalid bytes that the server then rejects
        # with "Failed to parse input".
        prompt_text = _build_builtin_prompt_text(n_input)
        prompt_tokens = []  # not used below when corpus_tokens is None

    # Always send the prompt as pre-tokenized integer IDs.
    # Sending a raw text string causes llama-server to run its tokenizer +
    # (in some builds) chat-template / structured-output parsers on the input
    # path; with --spec-type draft-mtp this has been observed to fail with
    # HTTP 500 "Failed to parse input at pos 0:" followed by garbled BPE
    # fragments.  Passing token IDs skips all server-side string parsing and
    # is identical in semantics — llama-server accepts both forms for
    # the "prompt" field of /completion.
    if not prompt_tokens:
        # Built-in passage path: tokenize the prepared text now.
        try:
            prompt_tokens = tokenize_text(base_url, prompt_text)
            # Trim/pad to the requested length so the test pair is honoured.
            if len(prompt_tokens) > n_input:
                prompt_tokens = prompt_tokens[:n_input]
            elif len(prompt_tokens) < n_input:
                # Tile to reach n_input (rare: only if 5 chars/token estimate
                # under-shot, e.g. mostly-ASCII English at <5 cpt).
                base = list(prompt_tokens)
                while len(prompt_tokens) < n_input and base:
                    prompt_tokens.extend(base)
                prompt_tokens = prompt_tokens[:n_input]
        except Exception as e:
            print(f"  Warning: tokenize failed ({e}); falling back to text prompt.")
            # prompt_text already set; leave prompt_tokens empty as signal.
            prompt_tokens = []

    # Clear KV cache before test
    print(f"  Clearing KV cache...")
    erase_slot(base_url)
    time.sleep(1.0)

    print(f"  Running benchmark: {format_size(n_input)} in -> {format_size(n_output)} out ...")

    payload = {
        # Prefer token IDs (avoids server-side string parsing).
        # Fall back to text only if tokenize failed above.
        "prompt": prompt_tokens if prompt_tokens else prompt_text,
        "n_predict": n_output,
        "cache_prompt": False,
        # Force fully deterministic greedy decoding.  With --spec-type
        # draft-mtp, any stochastic sampling (temperature>0, top_p<1, top_k>1,
        # min_p>0) can cause the draft-verification path to fail with
        # HTTP 500 "Failed to parse input at pos 0:".  Pinning every sampler
        # to a pass-through value AND restricting the sampler chain to just
        # top_k eliminates that failure mode and makes results reproducible.
        "temperature": 0,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "typical_p": 1.0,
        "samplers": ["top_k"],
        # ignore_eos forces generation of exactly n_predict tokens so decode
        # speed is measured over the full requested sequence length.
        "ignore_eos": True,
        "stream": False,
        # --- Disable any output post-parsing (chat template / reasoning /
        #     tool-call PEG parsers).  In recent llama.cpp builds, even on
        #     the /completion endpoint, if the GGUF carries a chat template
        #     with reasoning tokens (DeepSeek <think>, GPT-OSS <|channel|>,
        #     etc.) the server may invoke common_chat_peg_parse on the
        #     generated text.  With MTP speculative decoding the draft can
        #     produce degenerate token sequences that fail this parser with
        #     HTTP 500 "Failed to parse input at pos 0:".  These extra
        #     fields are accepted (and silently ignored) by older builds
        #     and disable the parser in newer ones.
        "reasoning_format": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "parse_tool_calls": False,
        "thinking_forced_open": False,
    }

    # Dynamic timeout: allow ~2 s/token decode plus a prefill allowance for
    # large prompts (assume a conservative 50 tok/s prefill floor), min 600s;
    # scaled by --timeout-multiplier for hardware slower than the assumption
    timeout_s = max(600, n_output * 2 + n_input / 50 + 300) * timeout_multiplier

    error_result = {
        "n_input": n_input, "n_output": n_output,
        "input_label": format_size(n_input), "output_label": format_size(n_output),
        "tokens_evaluated": 0, "tokens_predicted": 0,
        "prompt_n": 0, "prompt_ms": 0,
        "prompt_per_token_ms": 0, "prompt_per_second": 0,
        "predicted_n": 0, "predicted_ms": 0,
        "predicted_per_token_ms": 0, "predicted_per_second": 0,
        "draft_n": 0, "draft_n_accepted": 0,
        "total_time_s": 0, "error": None,
    }

    def _do_request(payload: dict, endpoint: str = "/completion") -> requests.Response:
        return http_post(
            f"{base_url}{endpoint}",
            json=payload,
            timeout=timeout_s,
        )

    def _is_chat_parse_500(r: requests.Response | None) -> bool:
        if r is None or r.status_code != 500:
            return False
        try:
            return "Failed to parse input at pos" in r.text
        except Exception:
            return False

    start_time = time.perf_counter()
    resp = None
    try:
        resp = _do_request(payload)
        # If the server's chat-template PEG parser blew up on the model's
        # output (common with --spec-type draft-mtp + a GGUF that ships a
        # reasoning-enabled chat template), retry once via the OpenAI text
        # completions endpoint.  /v1/completions uses the same backend but
        # a different request handler that does NOT invoke the chat parser.
        if _is_chat_parse_500(resp):
            print("  Detected chat-parser 500; retrying via /v1/completions ...")
            # /v1/completions uses 'max_tokens' instead of 'n_predict' and
            # does not accept some llama-specific fields; build a minimal
            # OAI-compatible payload.
            oai_payload = {
                "prompt": payload["prompt"],
                "max_tokens": n_output,
                "temperature": 0,
                "top_p": 1.0,
                "stream": False,
                "ignore_eos": True,
                "cache_prompt": False,
                "samplers": ["top_k"],
                "top_k": 1,
            }
            erase_slot(base_url)
            start_time = time.perf_counter()
            resp = _do_request(oai_payload, endpoint="/v1/completions")
        if resp.status_code == 500:
            try:
                body = resp.text[:600]
            except Exception:
                body = "(no body)"
            print(f"  Server 500. Body: {body}")
            if "Failed to parse input at pos" in body:
                print("  >>> This is a server-side chat-template PEG parser error.")
                print("  >>> Add the following to your llama-server launch and restart:")
                print("        --reasoning-format none --chat-template chatml")
                print("  >>> Or test without MTP to confirm the cause:")
                print("        (drop --spec-type draft-mtp --spec-draft-n-max 3)")
        resp.raise_for_status()
    except requests.exceptions.ReadTimeout:
        # 非流式请求在收到完整响应前不会返回任何数据，因此这里的超时既可能发生在
        # prefill(处理 n_input 个输入 token)阶段，也可能发生在 decode(生成 n_output
        # 个输出 token)阶段——是客户端等待超时，不是 llama-server 自身报错。
        error_result["error"] = (
            f"客户端超时 ({timeout_s:.0f}s，输入{n_input} tokens/输出{n_output} tokens)："
            f"服务端未在此时间内返回完整响应，可能仍在 prefill 或 decode 中"
        )
        return error_result
    except requests.exceptions.ConnectionError:
        error_result["error"] = "连接失败"
        return error_result
    except requests.exceptions.HTTPError as e:
        body = ""
        try:
            body = resp.text[:600] if resp is not None else ""
        except Exception:
            pass
        error_result["error"] = f"{e}" + (f" | Server: {body}" if body else "")
        return error_result
    except Exception as e:
        error_result["error"] = str(e)
        return error_result

    elapsed = time.perf_counter() - start_time
    result = resp.json()
    timings = result.get("timings", {})

    # Normalize OAI /v1/completions response shape to /completion shape so
    # downstream code can read tokens_evaluated / tokens_predicted uniformly.
    if "tokens_evaluated" not in result and "usage" in result:
        usage = result.get("usage") or {}
        result["tokens_evaluated"] = usage.get("prompt_tokens", 0)
        result["tokens_predicted"] = usage.get("completion_tokens", 0)

    # Save prompt text AFTER inference so detokenize doesn't compete
    # with the GPU for server resources during the benchmark.
    if save_prompt_path:
        try:
            save_text = prompt_text if prompt_text else ""
            if not save_text and prompt_tokens:
                save_text = detokenize_tokens(base_url, prompt_tokens)
            with open(save_prompt_path, "w", encoding="utf-8") as fh:
                fh.write(save_text)
            tok_count = result.get("tokens_evaluated", len(prompt_tokens))
            print(f"  Prompt saved: {save_prompt_path} ({tok_count} tokens)")
        except OSError as e:
            print(f"  Warning: Failed to save prompt: {e}")
        except Exception as e:
            print(f"  Warning: Failed to save/detokenize prompt: {e}")

    return {
        "n_input": n_input,
        "n_output": n_output,
        "input_label": format_size(n_input),
        "output_label": format_size(n_output),
        "tokens_evaluated": result.get("tokens_evaluated", 0),
        "tokens_predicted": result.get("tokens_predicted", 0),
        "prompt_n": timings.get("prompt_n", 0),
        "prompt_ms": timings.get("prompt_ms", 0),
        "prompt_per_token_ms": timings.get("prompt_per_token_ms", 0),
        "prompt_per_second": timings.get("prompt_per_second", 0),
        "predicted_n": timings.get("predicted_n", 0),
        "predicted_ms": timings.get("predicted_ms", 0),
        "predicted_per_token_ms": timings.get("predicted_per_token_ms", 0),
        "predicted_per_second": timings.get("predicted_per_second", 0),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
        "total_time_s": elapsed,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Concurrent benchmark helpers
# ---------------------------------------------------------------------------

def _run_concurrent_task_worker(
    base_url: str,
    task_id: int,
    prompt_tokens: list,
    n_output: int,
    barrier: threading.Barrier,
    timeout_s: float,
    results_out: list,
    lock: threading.Lock,
) -> None:
    """Worker thread: waits at the Barrier then fires one streaming /completion.

    Measures client-side TTFT (time to first decoded token) and collects
    server-side timings from the final SSE chunk.
    """
    barrier.wait()                          # all threads start simultaneously

    payload = {
        "prompt": prompt_tokens,
        "n_predict": n_output,
        "cache_prompt": False,
        "temperature": 0,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "typical_p": 1.0,
        "samplers": ["top_k"],
        "ignore_eos": True,
        "stream": True,
        "reasoning_format": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "parse_tool_calls": False,
        "thinking_forced_open": False,
    }

    t_start = time.perf_counter()
    ttft_s = None
    token_count = 0
    server_timings: dict = {}
    error_msg = None
    got_stop = False

    try:
        with http_post(
            f"{base_url}/completion",
            json=payload,
            stream=True,
            timeout=timeout_s,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="replace")
                # llama-server streams SSE: "data: {...}"
                if line.startswith("data: "):
                    data_str = line[6:]
                else:
                    data_str = line
                try:
                    chunk = json.loads(data_str)
                except (json.JSONDecodeError, ValueError):
                    continue

                # The server aborts a stream with an error chunk instead of a stop chunk.
                if chunk.get("error"):
                    err = chunk["error"]
                    error_msg = "服务端中止: " + str(err.get("message", err) if isinstance(err, dict) else err)
                    break

                content = chunk.get("content", "")
                if content:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t_start
                    token_count += 1

                if chunk.get("stop", False):
                    got_stop = True
                    server_timings = chunk.get("timings", {})
                    break

            if not got_stop and error_msg is None:
                error_msg = f"流在 stop 之前结束（已收到 {token_count} 个 token）"

    except requests.exceptions.ReadTimeout:
        # 流式请求已收到过 token，说明是 decode 阶段超时；ttft_s 仍为 None
        # 则说明服务端连 prefill 都还没处理完（客户端等待超时，非服务端报错）。
        if ttft_s is None:
            error_msg = f"客户端超时 ({timeout_s:.0f}s)：Prefill 阶段未完成（服务端可能仍在处理输入 prompt）"
        else:
            error_msg = f"客户端超时 ({timeout_s:.0f}s)：Decode 阶段超时（已生成 {token_count} 个 token 后停止响应）"
    except requests.exceptions.ConnectionError as exc:
        error_msg = f"连接失败: {exc}"
    except requests.exceptions.HTTPError as exc:
        error_msg = str(exc)
    except Exception as exc:
        error_msg = str(exc)

    total_time_s = time.perf_counter() - t_start

    task_result = {
        "task_id":           task_id,
        "ttft_s":            round(ttft_s, 3) if ttft_s is not None else None,
        "total_time_s":      round(total_time_s, 3),
        "tokens_generated":  token_count,
        # Client TPS = tokens / wall-clock total (includes prefill wait)
        "client_tps":        round(token_count / total_time_s, 2)
                             if total_time_s > 0 else 0.0,
        # Client decode TPS = tokens / (total - TTFT), pure decode throughput from client side
        "client_decode_tps": round((token_count - 1) / (total_time_s - ttft_s), 2)
                             if (ttft_s is not None and total_time_s > ttft_s) else 0.0,
        # Server-reported per-slot timings (last SSE chunk)
        "server_prefill_tps": server_timings.get("prompt_per_second", 0.0),
        "server_decode_tps":  server_timings.get("predicted_per_second", 0.0),
        "server_prefill_ms":  server_timings.get("prompt_ms", 0.0),
        "error":             error_msg,
    }

    with lock:
        results_out.append(task_result)


def _prepare_concurrent_prompt(
    base_url: str,
    task_id: int,
    n_input: int,
    token_cache: dict,
    corpus_tokens: list | None,
) -> list:
    """Build a distinct list of prompt token IDs for one concurrent task.

    Uses *task_id × n_input* as the corpus offset so every concurrent slot
    receives a different slice of the input text.
    """
    offset = task_id * n_input

    if corpus_tokens is not None:
        total = len(corpus_tokens)
        start = offset % total
        end = start + n_input
        if end <= total:
            return list(corpus_tokens[start:end])
        # wrap-around
        part = list(corpus_tokens[start:]) + list(corpus_tokens)
        while len(part) < n_input:
            part += corpus_tokens
        return part[:n_input]

    if n_input in token_cache:
        base = token_cache[n_input]
        start = offset % max(len(base), 1)
        part = list(base[start:]) + list(base)
        while len(part) < n_input:
            part += list(base)
        return part[:n_input]

    # Last resort: tokenize built-in passage text on the fly
    try:
        text = _build_builtin_prompt_text(n_input)
        tokens = tokenize_text(base_url, text)
        if len(tokens) > n_input:
            tokens = tokens[:n_input]
        while len(tokens) < n_input and tokens:
            tokens = tokens + tokens
        return tokens[:n_input]
    except Exception:
        return []


def run_concurrent_benchmark(
    base_url: str,
    n_input: int,
    n_output: int,
    n_concurrent: int,
    token_cache: dict,
    corpus_tokens: list | None = None,
    timeout_multiplier: float = 1.0,
) -> dict:
    """Launch *n_concurrent* /completion requests simultaneously.

    Each task gets a different corpus slice so all prompts are distinct.
    Returns a dict with per-task results and aggregate metrics:

    - ``aggregate_tps``    : total decoded tokens across all tasks / wall time
    - ``avg_ttft_s``       : mean time-to-first-token across tasks
    - ``max_ttft_s``       : worst-case TTFT (often limited by the slowest slot)
    - ``avg_client_tps``   : mean per-task client-side tokens/s
    - ``avg_server_decode_tps`` : mean per-slot server-reported decode speed
    """
    print(f"  Preparing {n_concurrent} × {n_input}-token prompt(s)...")

    task_prompts = [
        _prepare_concurrent_prompt(base_url, i, n_input, token_cache, corpus_tokens)
        for i in range(n_concurrent)
    ]

    # Erase all slots before the concurrent run so there is no KV residual.
    print("  Clearing KV cache slots...")
    for slot_id in range(n_concurrent):
        erase_slot(base_url, slot_id)
    time.sleep(0.5)

    # Include a prefill allowance for large prompts (conservative 50 tok/s floor)
    timeout_s = float(max(600, n_output * 2 + n_input / 50 + 300) * timeout_multiplier)
    results_list: list = []
    lock = threading.Lock()
    barrier = threading.Barrier(n_concurrent)

    threads = [
        threading.Thread(
            target=_run_concurrent_task_worker,
            args=(base_url, i, task_prompts[i], n_output,
                  barrier, timeout_s, results_list, lock),
            daemon=True,
        )
        for i in range(n_concurrent)
    ]

    wall_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout_s + 10)
    wall_time_s = time.perf_counter() - wall_start

    results_list.sort(key=lambda x: x["task_id"])
    ok = [r for r in results_list if not r["error"]]

    if not ok:
        return {
            "n_concurrent": n_concurrent,
            "n_input": n_input,    "n_output": n_output,
            "input_label": format_size(n_input),
            "output_label": format_size(n_output),
            "error": "所有任务均失败",
        }

    total_tokens  = sum(r["tokens_generated"] for r in ok)
    valid_ttft    = [r["ttft_s"] for r in ok if r["ttft_s"] is not None]
    valid_srv_dec = [r["server_decode_tps"] for r in ok if r["server_decode_tps"]]

    return {
        "n_concurrent":          n_concurrent,
        "n_input":               n_input,
        "n_output":              n_output,
        "input_label":           format_size(n_input),
        "output_label":          format_size(n_output),
        "wall_time_s":           round(wall_time_s, 3),
        "task_results":          results_list,
        "tasks_ok":              len(ok),
        "tasks_failed":          n_concurrent - len(ok),
        "total_tokens_generated": total_tokens,
        # ---- aggregate metrics ----
        "aggregate_tps":         round(total_tokens / wall_time_s, 2)
                                 if wall_time_s > 0 else 0.0,
        "avg_ttft_s":            round(sum(valid_ttft) / len(valid_ttft), 3)
                                 if valid_ttft else None,
        "max_ttft_s":            round(max(valid_ttft), 3) if valid_ttft else None,
        "avg_client_decode_tps": round(sum(r["client_decode_tps"] for r in ok) / len(ok), 2),
        "avg_client_tps":        round(sum(r["client_tps"] for r in ok) / len(ok), 2),
        "avg_server_decode_tps": round(sum(valid_srv_dec) / len(valid_srv_dec), 2)
                                 if valid_srv_dec else 0.0,
        "error":                 None,
    }


def format_size(n: int) -> str:
    """Format token count as human-readable size (e.g. 1K, 2K)."""
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return str(n)


# Unified CSV layout shared with vllm_bench.py; the first block mirrors the
# bench_report.py xlsx column order so CSV and xlsx can be checked side by side.
UNIFIED_CSV_COLUMNS = [
    "模型", "精度", "目标输入 tokens", "目标输出 tokens", "投机解码", "框架标签", "并发数",
    "平均 TTFT (s)", "单请求解码 TPS (tok/s)", "聚合吞吐 (tok/s)",
    "系统内存峰值 (GB)", "GPU显存峰值合计 (GB)",
    "状态", "OS", "GPU", "框架", "框架版本",
    "实际输入 tokens", "实际输出 tokens", "最大 TTFT (s)", "Prefill t/s",
    "Draft Accepted/Total", "Draft Acceptance Rate", "总耗时 (s)",
]
LLAMA_TAIL_COLUMNS = ["平均每槽客户端解码 TPS (tok/s)", "平均每槽客户端 TPS (tok/s)", "模型文件"]

_PRECISION_RE = re.compile(
    r"[-_.]((?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]+)*|F16|BF16|F32|FP16|FP8|INT4|INT8|MXFP4))$",
    re.IGNORECASE,
)


def split_model_precision(model_file: str) -> tuple[str, str]:
    """'Qwen3.8-27B-UD-Q4_K_M.gguf' -> ('Qwen3.8-27B', 'UD-Q4_K_M')."""
    stem = re.sub(r"\.gguf$", "", model_file, flags=re.IGNORECASE)
    m = _PRECISION_RE.search(stem)
    if not m:
        return stem, ""
    return stem[:m.start()], m.group(1)


def detect_os_name() -> str:
    """'Windows', or the Linux distro name (e.g. 'Ubuntu') from /etc/os-release."""
    if IS_WINDOWS:
        return "Windows"
    try:
        with open("/etc/os-release", encoding="utf-8") as f:
            for line in f:
                if line.startswith("NAME="):
                    name = line.split("=", 1)[1].strip().strip('"').split()[0]
                    return name or "Linux"
    except OSError:
        pass
    return platform.system() or "Linux"


def spec_decode_desc(spec_type: str | None, draft_n_max: int | None, used_draft: bool) -> str:
    """Summary text such as 'mtp (draft-n-max=3)'; '' when speculative decoding is off."""
    if not spec_type and not used_draft:
        return ""
    method = re.sub(r"^draft-", "", (spec_type or "").strip().lower()) or "类型未指定(请用 --spec-type)"
    n = str(draft_n_max) if draft_n_max is not None else "未指定(请用 --spec-draft-n-max)"
    return f"{method} (draft-n-max={n})"


def spec_decode_label(spec_type: str | None, draft_n_max: int | None, used_draft: bool) -> str:
    """'draft-mtp' + 3 -> 'mtp=3'; no speculative decoding -> 'off'."""
    if not spec_type and not used_draft:
        return "off"
    method = re.sub(r"^draft-", "", (spec_type or "spec").strip().lower()) or "spec"
    return f"{method}={draft_n_max}" if draft_n_max is not None else method


def llama_framework_label(model_info: dict, version_tag: str | None) -> str:
    if version_tag:
        return version_tag
    build_num = model_info.get("build_number")
    return f"llama.cpp_b{build_num}" if build_num else f"llama.cpp_{_format_llama_version(model_info)}"


def save_csv(
    results: list,
    concurrent_results: list,
    filepath: str,
    sys_info: dict,
    model_info: dict,
    spec_type: str | None = None,
    spec_draft_n_max: int | None = None,
    version_tag: str | None = None,
):
    """Save serial (并发数=1) and concurrent results into one unified CSV."""
    model_path = model_info.get("model_path", "Unknown")
    model_file = os.path.basename(model_path) if model_path != "Unknown" else "Unknown"
    model_name, precision = split_model_precision(model_file)

    inf_idx = _find_inference_gpu_index(sys_info.get("gpus", []))
    gpu = sys_info["gpus"][inf_idx] if sys_info.get("gpus") else {}

    used_draft = any(r.get("draft_n", 0) > 0 for r in results)
    common = {
        "模型": model_name,
        "精度": precision,
        "投机解码": spec_decode_label(spec_type, spec_draft_n_max, used_draft),
        "框架标签": llama_framework_label(model_info, version_tag),
        "OS": detect_os_name(),
        "GPU": gpu.get("name", "Unknown"),
        "框架": "llama.cpp",
        "框架版本": _format_llama_version(model_info),
        "模型文件": model_file,
    }

    def mem_cols(r: dict, fallback: bool) -> dict:
        ram = r.get("system_ram_used_gb", sys_info.get("system_ram_used_gb", 0) if fallback else 0)
        vram_mb = r.get("gpu_vram_used_mb", gpu.get("vram_used_mb", 0) if fallback else 0)
        return {
            "系统内存峰值 (GB)": f"{ram:.1f}" if ram else "N/A",
            "GPU显存峰值合计 (GB)": f"{vram_mb / 1024:.1f}" if vram_mb > 0 else "N/A",
        }

    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=UNIFIED_CSV_COLUMNS + LLAMA_TAIL_COLUMNS)
        writer.writeheader()
        for r in results:
            row = {**common, **mem_cols(r, True),
                   "目标输入 tokens": r["n_input"], "目标输出 tokens": r["n_output"],
                   "并发数": 1, "状态": r.get("error") or "OK"}
            if not r.get("error"):
                ttft_s = r.get("prompt_ms", 0) / 1000
                total_s = r.get("total_time_s", 0)
                draft_n = r.get("draft_n", 0)
                draft_acc = r.get("draft_n_accepted", 0)
                row.update({
                    "平均 TTFT (s)": f"{ttft_s:.3f}",
                    "最大 TTFT (s)": f"{ttft_s:.3f}",
                    "单请求解码 TPS (tok/s)": f"{r.get('predicted_per_second', 0):.2f}",
                    # Same definition as the concurrent/vLLM rows: output tokens / wall time incl. prefill.
                    "聚合吞吐 (tok/s)": (f"{r.get('tokens_predicted', 0) / total_s:.2f}"
                                        if total_s > 0 else ""),
                    "实际输入 tokens": round(r.get("tokens_evaluated", 0)),
                    "实际输出 tokens": round(r.get("tokens_predicted", 0)),
                    "Prefill t/s": (f"{r.get('tokens_evaluated', 0) / ttft_s:.2f}"
                                    if ttft_s > 0 else ""),
                    "Draft Accepted/Total": f"{draft_acc}/{draft_n}" if draft_n > 0 else "",
                    "Draft Acceptance Rate": f"{draft_acc / draft_n:.3f}" if draft_n > 0 else "",
                    "总耗时 (s)": f"{r.get('total_time_s', 0):.2f}",
                })
            writer.writerow(row)

        for r in concurrent_results:
            failed = bool(r.get("error")) and not r.get("tasks_ok")
            row = {**common, **mem_cols(r, False),
                   "目标输入 tokens": r.get("n_input", ""), "目标输出 tokens": r.get("n_output", ""),
                   "并发数": r.get("n_concurrent", ""),
                   "状态": r.get("error") if failed else (
                       "OK" if not r.get("tasks_failed")
                       else f"OK ({r['tasks_failed']}/{r['n_concurrent']} 任务失败)")}
            if not failed:
                ok_n = r.get("tasks_ok") or 1
                row.update({
                    "平均 TTFT (s)": f"{r['avg_ttft_s']:.3f}" if r.get("avg_ttft_s") is not None else "",
                    "最大 TTFT (s)": f"{r['max_ttft_s']:.3f}" if r.get("max_ttft_s") is not None else "",
                    "单请求解码 TPS (tok/s)": f"{r['avg_server_decode_tps']:.2f}",
                    "聚合吞吐 (tok/s)": f"{r['aggregate_tps']:.2f}",
                    "实际输出 tokens": round(r.get("total_tokens_generated", 0) / ok_n),
                    "总耗时 (s)": f"{r['wall_time_s']:.2f}",
                    "平均每槽客户端解码 TPS (tok/s)": f"{r['avg_client_decode_tps']:.2f}",
                    "平均每槽客户端 TPS (tok/s)": f"{r['avg_client_tps']:.2f}",
                })
            writer.writerow(row)


def save_html(results: list, filepath: str, model_info: dict, sys_info: dict):
    """Save benchmark results as a styled HTML report with tables."""
    model_path = model_info.get("model_path", "Unknown")
    model_name = os.path.basename(model_path) if model_path != "Unknown" else "Unknown"
    n_ctx = model_info.get("default_generation_settings", {}).get("n_ctx", "N/A")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    inf_idx = _find_inference_gpu_index(sys_info.get("gpus", []))
    gpu = sys_info["gpus"][inf_idx] if sys_info.get("gpus") else {}
    gpu_name = gpu.get("name", "Unknown")

    llama_ver = _format_llama_version(model_info)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLM Benchmark Results - {timestamp}</title>
<style>
  body {{
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    margin: 20px auto; max-width: 1600px;
    background: #f5f5f5; color: #333;
  }}
  h1 {{ color: #1a237e; border-bottom: 3px solid #3f51b5; padding-bottom: 10px; }}
  h2 {{ color: #283593; margin-top: 30px; }}
  .info {{
    background: #e8eaf6; padding: 15px; border-radius: 8px; margin: 15px 0;
  }}
  .info p {{ margin: 5px 0; }}
  table {{
    border-collapse: collapse; width: 100%; background: white;
    border-radius: 8px; overflow: hidden;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 15px 0;
  }}
  th {{
    background: #87CEEB; color: #333; padding: 12px 15px;
    text-align: right; font-weight: 600;
  }}
  th:first-child {{ text-align: left; }}
  td {{ padding: 10px 15px; border-bottom: 1px solid #e0e0e0; text-align: right; }}
  td:first-child {{ text-align: left; font-weight: 600; }}
  tr:nth-child(even) {{ background: #fafafa; }}
  tr:hover {{ background: #e8eaf6; }}
  .error {{ color: #d32f2f; font-weight: bold; }}
  .speed {{ color: #1b5e20; font-weight: bold; font-size: 1.05em; }}
  footer {{ margin-top: 30px; color: #666; font-size: 0.9em; }}
</style>
</head>
<body>

<h1>LLM Benchmark Results (llama.cpp Vulkan Backend)</h1>

<h2>Benchmark Results</h2>
<table>
<tr>
  <th>模型</th><th>目标输入 tokens</th><th>目标输出 tokens</th>
  <th>实际输入 tokens</th><th>实际输出 tokens</th>
  <th>TTFT (ms)</th><th>TTFT (s)</th>
  <th>Prefill t/s</th><th>解码速率 (tok/s)</th><th>Draft Accepted/Total</th><th>Draft Acceptance Rate</th><th>总耗时 (s)</th>
  <th>GPU</th><th>系统内存峰值 (GB)</th><th>GPU显存峰值 (GB)</th>
</tr>
"""

    for r in results:
        ram_used = r.get("system_ram_used_gb", sys_info.get("system_ram_used_gb", 0))
        vram_mb = r.get("gpu_vram_used_mb", gpu.get("vram_used_mb", 0))
        gpu_vram_used_gb = round(vram_mb / 1024, 1) if vram_mb > 0 else "N/A"
        if r.get("error"):
            html += (
                f'<tr><td>{model_name}</td>'
                f'<td>{r["n_input"]}</td><td>{r["n_output"]}</td>'
                f'<td colspan="9" class="error">{r["error"]}</td>'
                f'<td>{gpu_name}</td><td>{ram_used:.1f}</td>'
                f'<td>{gpu_vram_used_gb}</td></tr>\n'
            )
        else:
            ttft_ms = r["prompt_ms"]
            draft_n = r.get("draft_n", 0)
            draft_n_accepted = r.get("draft_n_accepted", 0)
            if draft_n > 0:
                accept_rate_str = f'{draft_n_accepted / draft_n:.3f}'
                accepted_total_str = f'{draft_n_accepted}/{draft_n}'
            else:
                accept_rate_str = 'N/A'
                accepted_total_str = 'N/A'
            prefill_tps_str = f'{r["tokens_evaluated"] / (ttft_ms / 1000):.2f}' if ttft_ms > 0 else 'N/A'
            html += (
                f'<tr><td>{model_name}</td>'
                f'<td>{r["n_input"]}</td><td>{r["n_output"]}</td>'
                f'<td>{r["tokens_evaluated"]}</td><td>{r["tokens_predicted"]}</td>'
                f'<td>{ttft_ms:.2f}</td><td>{ttft_ms / 1000:.2f}</td>'
                f'<td class="speed">{prefill_tps_str}</td>'
                f'<td class="speed">{r["predicted_per_second"]:.2f}</td>'
                f'<td>{accepted_total_str}</td>'
                f'<td>{accept_rate_str}</td>'
                f'<td>{r["total_time_s"]:.2f}</td>'
                f'<td>{gpu_name}</td><td>{ram_used:.1f}</td>'
                f'<td>{gpu_vram_used_gb}</td></tr>\n'
            )

    html += "</table>\n"

    html += f"""
<h2>Model Information</h2>
<div class="info">
  <p><strong>Model:</strong> {model_path}</p>
  <p><strong>Context Size:</strong> {n_ctx}</p>
  <p><strong>Backend:</strong> Vulkan (Intel GPU)</p>
  <p><strong>Prompt Cache:</strong> Disabled (KV cache erased before each test)</p>
  <p><strong>Timestamp:</strong> {timestamp}</p>
</div>

<h2>System Information</h2>
<div class="info">
  <p><strong>OS:</strong> {sys_info['os']}</p>
  <p><strong>CPU:</strong> {sys_info['cpu']}</p>
  <p><strong>System RAM:</strong> {sys_info['system_ram_total_gb']:.1f} GB total, {sys_info['system_ram_used_gb']:.1f} GB used</p>
  <p><strong>llama.cpp:</strong> {llama_ver}</p>
{''.join(f'  <p><strong>GPU {i}:</strong> {g["name"]} | VRAM: {str(round(g["vram_mb"] / 1024, 1)) + " GB" if g["vram_mb"] > 0 else "N/A"}{" | Used: " + str(round(g.get("vram_used_mb", 0) / 1024, 1)) + " GB" if g.get("vram_used_mb", 0) > 0 else ""} | Driver: {g["driver_version"]}{" | Vulkan: " + g["vulkan_device"] if g.get("vulkan_device") else ""}</p>' + chr(10) for i, g in enumerate(sys_info.get('gpus', [])))}</div>
"""

    html += f"""
<footer>
  <p>Generated by llm_bench.py on {timestamp}</p>
</footer>
</body>
</html>"""

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(html)


def _append_concurrent_html(filepath: str, concurrent_results: list) -> None:
    """Append a concurrent-benchmark section to an existing HTML report file."""
    if not concurrent_results:
        return

    rows_html = ""
    for r in concurrent_results:
        vram_mb = r.get("gpu_vram_used_mb", 0)
        gpu_vram_str = f"{vram_mb / 1024:.1f} GB" if vram_mb > 0 else "N/A"
        ram_used = r.get("system_ram_used_gb", 0)
        ram_str = f"{ram_used:.1f} GB" if ram_used else "N/A"
        if r.get("error") and not r.get("tasks_ok"):
            rows_html += (
                f"<tr><td>{r.get('n_concurrent','?')}</td>"
                f"<td>{r.get('input_label','?')} → {r.get('output_label','?')}</td>"
                f"<td colspan='7' class='error'>ERROR: {r['error']}</td>"
                f"<td>{ram_str}</td><td>{gpu_vram_str}</td></tr>\n"
            )
            continue

        task_rows = ""
        for t in r.get("task_results", []):
            ttft_str   = f"{t['ttft_s']:.3f}" if t.get("ttft_s") is not None else "—"
            cdtps_str  = f"{t['client_decode_tps']:.2f}" if not t.get("error") else "—"
            ctps_str   = f"{t['client_tps']:.2f}" if not t.get("error") else "—"
            stps_str   = f"{t['server_decode_tps']:.2f}" if not t.get("error") else "—"
            tot_str    = f"{t['total_time_s']:.3f}" if not t.get("error") else "—"
            err_str    = f"<span class='error'>{t['error']}</span>" if t.get("error") else "OK"
            task_rows += (
                f"<tr style='background:#f9f9f9; font-size:0.9em'>"
                f"<td colspan='2' style='padding-left:2em; color:#555'>"
                f"  Task {t['task_id']}</td>"
                f"<td></td><td></td>"
                f"<td>{ttft_str}</td>"
                f"<td>{cdtps_str}</td>"
                f"<td>{ctps_str}</td>"
                f"<td>{stps_str}</td>"
                f"<td>{tot_str}</td>"
                f"<td>{err_str}</td>"
                f"<td></td><td></td></tr>\n"
            )

        rows_html += (
            f"<tr>"
            f"<td><strong>{r['n_concurrent']}</strong></td>"
            f"<td>{r['input_label']} → {r['output_label']}</td>"
            f"<td class='speed'>{r['aggregate_tps']:.2f}</td>"
            f"<td>{r['avg_ttft_s']:.3f}</td>"
            f"<td>{r['avg_client_decode_tps']:.2f}</td>"
            f"<td>{r['avg_client_tps']:.2f}</td>"
            f"<td>{r['avg_server_decode_tps']:.2f}</td>"
            f"<td>{r.get('max_ttft_s', 0):.3f}</td>"
            f"<td>{r['wall_time_s']:.3f}</td>"
            f"<td>—</td>"
            f"<td>{ram_str}</td>"
            f"<td>{gpu_vram_str}</td>"
            f"</tr>\n"
            + task_rows
        )

    section = f"""
<!-- Concurrent Benchmark Section -->
<h2>并发压测结果</h2>
<p style="color:#555; font-size:0.92em">
  每行数据为 N 个请求同时到达服务器（使用 <code>threading.Barrier</code> 同步发起）。
  子行（灰色）为各 Task 的详细指标。
  <em>聚合吞吐</em> = 所有 slot 解码 token 总数 / 墙钟时间（反映服务器整体吞吐）。
</p>
<table>
<tr>
  <th>并发数</th>
  <th>输入 → 输出</th>
  <th>聚合吞吐 (tok/s)</th>
  <th>平均 TTFT (s)</th>
  <th>平均客户端解码 TPS</th>
  <th>平均客户端 TPS</th>
  <th>平均服务端解码 TPS</th>
  <th>最大 TTFT (s)</th>
  <th>墙钟耗时 (s)</th>
  <th>备注</th>
  <th>系统内存</th>
  <th>GPU显存</th>
</tr>
{rows_html}
</table>
"""

    # Insert section before </body>
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    content = content.replace("</body>", section + "\n</body>")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)


def average_results(all_results: list, repeat: int) -> list:
    """Average results across repeated runs, preserving positional order.

    Groups every *repeat* consecutive results for the same (input, output)
    pair and averages them independently.  This correctly handles test plans
    where the same pair appears at multiple positions (e.g. baseline
    measurements at the start, middle, and end to detect thermal drift).
    """
    numeric_keys = [
        "tokens_evaluated", "tokens_predicted",
        "prompt_n", "prompt_ms", "prompt_per_token_ms", "prompt_per_second",
        "predicted_n", "predicted_ms", "predicted_per_token_ms",
        "predicted_per_second", "draft_n", "draft_n_accepted",
        "total_time_s",
        "system_ram_used_gb", "gpu_vram_used_mb",
    ]

    averaged = []
    # Results are stored in order: for each test-pair position, *repeat*
    # consecutive entries were appended (skipped pairs produce 1 entry).
    i = 0
    while i < len(all_results):
        # Collect the consecutive block for this position
        block = [all_results[i]]
        j = i + 1
        while (j < len(all_results)
               and j - i < repeat
               # A timeout/slow-decode break leaves < repeat entries; without this the next
               # position with the same pair (e.g. the repeated baseline) is merged in.
               and all_results[j].get("_pos") == block[0].get("_pos")
               and all_results[j]["n_input"] == block[0]["n_input"]
               and all_results[j]["n_output"] == block[0]["n_output"]):
            block.append(all_results[j])
            j += 1

        valid = [r for r in block if not r.get("error")]
        if not valid:
            averaged.append(block[0])
        else:
            avg = dict(valid[0])
            for key in numeric_keys:
                avg[key] = sum(r[key] for r in valid) / len(valid)
            averaged.append(avg)
        i = j

    return averaged


def _average_concurrent_results(results: list) -> dict:
    """Average a list of concurrent benchmark results from repeated runs."""
    valid = [r for r in results if not r.get("error") and r.get("tasks_ok", 0) > 0]
    if not valid:
        return results[0]

    avg = dict(valid[0])
    numeric_keys_f2 = ["aggregate_tps", "avg_client_decode_tps", "avg_client_tps",
                       "avg_server_decode_tps"]
    numeric_keys_f3 = ["avg_ttft_s", "max_ttft_s", "wall_time_s"]
    numeric_keys_i  = ["total_tokens_generated"]
    numeric_keys_mem = ["system_ram_used_gb", "gpu_vram_used_mb"]

    for key in numeric_keys_f2:
        vals = [r[key] for r in valid if r.get(key) is not None]
        avg[key] = round(sum(vals) / len(vals), 2) if vals else None
    for key in numeric_keys_f3:
        vals = [r[key] for r in valid if r.get(key) is not None]
        avg[key] = round(sum(vals) / len(vals), 3) if vals else None
    for key in numeric_keys_i:
        vals = [r[key] for r in valid if r.get(key) is not None]
        avg[key] = round(sum(vals) / len(vals)) if vals else None
    for key in numeric_keys_mem:
        vals = [r[key] for r in valid if r.get(key) is not None]
        avg[key] = round(sum(vals) / len(vals), 3) if vals else None

    return avg


def make_skip_result(n_input: int, n_output: int, reason: str) -> dict:
    """Create a placeholder result for skipped tests."""
    return {
        "n_input": n_input, "n_output": n_output,
        "input_label": format_size(n_input), "output_label": format_size(n_output),
        "tokens_evaluated": 0, "tokens_predicted": 0,
        "prompt_n": 0, "prompt_ms": 0,
        "prompt_per_token_ms": 0, "prompt_per_second": 0,
        "predicted_n": 0, "predicted_ms": 0,
        "predicted_per_token_ms": 0, "predicted_per_second": 0,
        "draft_n": 0, "draft_n_accepted": 0,
        "total_time_s": 0,
        "error": reason,
    }


def _is_timeout_error(error_msg) -> bool:
    """True if error_msg is a client-side read timeout (vs. a server error
    or connection failure). Used to decide whether larger input sizes should
    be pre-emptively skipped, since a timeout at size N almost always means
    every larger input size will time out too."""
    return bool(error_msg) and str(error_msg).startswith("客户端超时")


def _concurrent_result_timed_out(result: dict) -> bool:
    """True if a concurrent-benchmark result failed because at least one task
    hit a client-side timeout (as opposed to e.g. a connection error)."""
    return any(_is_timeout_error(t.get("error"))
               for t in result.get("task_results", []) or [])


def _parse_token_count(s: str) -> int:
    """Parse a token count string like '1024', '1k', '64K' into an integer."""
    s = s.strip().lower()
    if s.endswith("k"):
        return int(s[:-1]) * 1024
    return int(s)


def parse_pair(s: str) -> tuple:
    """Parse an 'input:output' pair string (e.g. '1024:4096' or '1k:4k')."""
    parts = s.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid pair format '{s}', expected input:output (e.g. 1024:4096)")
    try:
        n_in = _parse_token_count(parts[0])
        n_out = _parse_token_count(parts[1])
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError(f"Invalid pair values '{s}'")
    return (n_in, n_out)


def _cjk_rjust(s, width):
    """Right-justify s to 'width' display columns, counting CJK chars as 2 columns."""
    dw = sum(2 if '\u4e00' <= c <= '\u9fff' else 1 for c in s)
    return ' ' * max(0, width - dw) + s


def _cjk_ljust(s, width):
    """Left-justify s to 'width' display columns, counting CJK chars as 2 columns."""
    dw = sum(2 if '\u4e00' <= c <= '\u9fff' else 1 for c in s)
    return s + ' ' * max(0, width - dw)


def main():
    parser = argparse.ArgumentParser(
        description="LLM Benchmark for llama.cpp Vulkan Backend REST API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python llm_bench.py --corpus humaneval_test.parquet
  python llm_bench.py --corpus humaneval_test.parquet --repeat 3
  python llm_bench.py --corpus humaneval_test.parquet --pairs 1k:1k 1k:64k 64k:1k
  python llm_bench.py --url http://127.0.0.1:8080
  python llm_bench.py --pairs 1024:1024 1024:4096 4096:1024""",
    )
    parser.add_argument(
        "--url", "-u",
        default=DEFAULT_SERVER_URL,
        help=f"llama.cpp server URL (default: {DEFAULT_SERVER_URL})",
    )
    parser.add_argument(
        "--spec-type",
        default=None,
        metavar="TYPE",
        help="Speculative decoding method used by llama-server (e.g. draft-mtp).",
    )
    parser.add_argument(
        "--spec-draft-n-max",
        type=int,
        default=None,
        metavar="N",
        help="Configured --spec-draft-n-max value for CSV reporting.",
    )
    parser.add_argument(
        "--version-tag",
        default=None,
        metavar="TAG",
        help="Framework label written to the CSV '框架标签' column "
             "(e.g. llama.cpp_0917_kvcache_fp16). Default: llama.cpp_b<build>.",
    )
    parser.add_argument(
        "--pairs", "-p",
        nargs="+",
        type=parse_pair,
        default=None,
        help="Input:output token pairs (e.g. 1024:4096 or 1k:4k). "
             "Default: built-in set of 11 pairs",
    )
    parser.add_argument(
        "--output", "-o",
        default="benchmark",
        help="Output file prefix (default: benchmark)",
    )
    parser.add_argument(
        "--repeat", "-r",
        type=int,
        default=1,
        help="Number of repetitions per test for averaging (default: 1)",
    )
    parser.add_argument(
        "--corpus", "-c",
        default=None,
        metavar="FILE",
        help="Plain-text corpus file used as prompt tokens (UTF-8). "
             "Recommended for accurate MTP benchmarking. "
             "Example: wikitext-103-raw/wiki.test.raw",
    )
    parser.add_argument(
        "--report-dir",
        default="reports",
        metavar="DIR",
        help="Directory for CSV/HTML report files (default: reports)",
    )
    parser.add_argument(
        "--save-prompts", "-s",
        default=None,
        metavar="DIR",
        help="Save each test's prompt text to a .txt file in this directory.",
    )
    parser.add_argument(
        "--same-prompt",
        action="store_true",
        default=False,
        help="Use the same prompt content for every repeat. "
             "Default: use different content (offset by input size) for each repeat.",
    )
    parser.add_argument(
        "--concurrent", "-j",
        type=int,
        nargs="+",
        default=[],
        metavar="N",
        help="Run concurrent benchmark with N simultaneous requests. "
             "Multiple values allowed (e.g. --concurrent 2 4 8). "
             "Requires llama-server started with --parallel N.",
    )
    parser.add_argument(
        "--concurrent-only",
        action="store_true",
        default=False,
        help="Skip the serial benchmark and run only concurrent benchmark(s). "
             "Must be used together with --concurrent.",
    )
    parser.add_argument(
        "--cool-down",
        type=int,
        default=0,
        metavar="SECS",
        help="Seconds to sleep between repeated runs to let GPU cool down (default: 0).",
    )
    parser.add_argument(
        "--timeout-multiplier",
        type=float,
        default=1.0,
        metavar="X",
        help="Multiply the computed client-side request timeout by X (default: 1.0). "
             "Increase this (e.g. 2.0) if large-context tests hit a client-side "
             "ReadTimeout while the server is still prefilling/decoding.",
    )
    parser.add_argument(
        "--skip-slow-decode",
        dest="skip_slow_decode",
        action="store_true",
        default=True,
        help="If a run's decode speed falls below --min-decode-tps, skip its "
             "remaining repeats and skip every larger input size too, since they "
             "would only be slower (default: on).",
    )
    parser.add_argument(
        "--no-skip-slow-decode",
        dest="skip_slow_decode",
        action="store_false",
        help="Disable --skip-slow-decode: always run every size/repeat.",
    )
    parser.add_argument(
        "--min-decode-tps",
        type=float,
        default=5.0,
        metavar="TPS",
        help="Decode tok/s threshold used by --skip-slow-decode (default: 5.0).",
    )

    args = parser.parse_args()
    base_url = args.url.rstrip("/")

    print("=" * 65)
    print("  LLM Benchmark - llama.cpp Vulkan Backend (Intel GPU)")
    print("=" * 65)

    # ---- Collect system info ----
    print("\nCollecting system information...")
    sys_info = get_system_info()
    print(format_system_info(sys_info))

    # ---- Check server health ----
    print(f"\nConnecting to {base_url} ...")
    if not check_server_health(base_url):
        print("ERROR: Server is not running or not healthy.")
        print("Please start llama-server with Vulkan backend, for example:")
        print("  llama-server.exe -m model.gguf -ngl 99 -c 65536 --no-cache-prompt")
        sys.exit(1)
    print("Server is healthy.")

    # ---- Get model info ----
    model_info = get_model_info(base_url)
    model_path = model_info.get("model_path", "Unknown")
    default_settings = model_info.get("default_generation_settings", {})
    n_ctx = default_settings.get("n_ctx", 0)
    build_num = model_info.get("build_number", "")
    build_commit = model_info.get("build_commit", "")
    llama_ver = _format_llama_version(model_info)
    print(f"Model : {model_path}")
    print(f"Context: {n_ctx} tokens")
    print(f"llama.cpp: {llama_ver}")

    test_pairs = args.pairs if args.pairs else DEFAULT_TEST_PAIRS
    print(f"Repeat : {args.repeat}")
    print(f"\nTest pairs (input -> output):")
    for n_in, n_out in test_pairs:
        print(f"  {format_size(n_in):>5} -> {format_size(n_out):<5}")

    all_results = []
    token_cache = {}  # cache generated token ID arrays

    # ---- Load corpus (if provided) ----
    corpus_tokens: list | None = None
    if args.corpus:
        print("\nLoading corpus file...")
        corpus_tokens = load_corpus_tokens(base_url, args.corpus)
        max_input_needed = max(
            (n_in for n_in, _ in test_pairs if (n_ctx == 0 or n_in < n_ctx)),
            default=0,
        )
        if max_input_needed > 0 and len(corpus_tokens) < max_input_needed:
            print(f"  Warning: corpus has {len(corpus_tokens):,} tokens but "
                  f"largest test input is {max_input_needed:,}. "
                  f"Corpus will be tiled for longer prompts.")

    # Pre-generate token IDs for the largest input size (corpus mode only).
    # For built-in passages we use text directly in run_benchmark, so no
    # pre-generation is needed there.
    all_input_sizes = set(n_in for n_in, _ in test_pairs)
    valid_input = [s for s in all_input_sizes if (n_ctx == 0 or s < n_ctx)]
    max_input = max(valid_input) if valid_input else 0
    if valid_input and corpus_tokens is not None:
        print(f"\nPre-generating {format_size(max_input)} prompt tokens...")
        token_cache[max_input] = generate_prompt_tokens(
            base_url, max_input, corpus_tokens)
        print("Done.")

    # ==== Warmup Run ====
    # The first inference compiles GPU shaders/kernels (Vulkan) or triggers
    # CUDA JIT kernel compilation for specific matrix sizes, causing inflated
    # TTFT. Run a short throwaway inference to warm up the server before
    # benchmarking starts. Use a small fixed size so it finishes quickly.
    warmup_n = 64
    print(f"\nRunning warmup inference ({format_size(warmup_n)} in, results discarded)...")
    # Build warmup prompt as token IDs (same reason as run_benchmark: avoid
    # server-side string parsing path that fails under --spec-type draft-mtp).
    warmup_tokens: list = []
    if corpus_tokens is not None and max_input in token_cache:
        warmup_tokens = list(token_cache[max_input][:warmup_n])
    if not warmup_tokens:
        try:
            warmup_tokens = tokenize_text(
                base_url, _build_builtin_prompt_text(warmup_n))[:warmup_n]
        except Exception:
            warmup_tokens = []
    erase_slot(base_url)
    try:
        warmup_payload = {
            "prompt": warmup_tokens if warmup_tokens
                      else _build_builtin_prompt_text(warmup_n),
            "n_predict": 16,
            "cache_prompt": False,
            # Match benchmark sampling so warmup exercises the same code path
            # and cannot leave the slot in an inconsistent state.
            "temperature": 0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "typical_p": 1.0,
            "samplers": ["top_k"],
            "ignore_eos": True,
            "stream": False,
        }
        wresp = http_post(
            f"{base_url}/completion", json=warmup_payload, timeout=300,
        )
        if wresp.status_code != 200:
            print(f"Warmup got HTTP {wresp.status_code}: {wresp.text[:300]}")
        else:
            print("Warmup done.")
    except Exception as e:
        print(f"Warmup failed (non-fatal): {e}")

    # ---- Collect VRAM usage after warmup (model is loaded & active) ----
    print("\nCollecting GPU VRAM usage (post-warmup)...")
    update_vram_usage(sys_info)
    for i, gpu in enumerate(sys_info.get("gpus", [])):
        used = gpu.get('vram_used_mb', 0)
        if used > 0:
            print(f"  GPU {i} VRAM Used: {used:.0f} MB ({used / 1024:.1f} GB)")

    # ==== Run Benchmark Pairs ====
    if args.concurrent_only:
        print()
        print("=" * 65)
        print("  Skipping serial benchmark (--concurrent-only)")
        print("=" * 65)
    else:
        print()
        print("=" * 65)
        print("  Running Benchmark")
        print("=" * 65)

        serial_timeout_n_in = None  # smallest n_in whose run hit a client timeout
        serial_slow_decode_n_in = None  # smallest n_in whose decode tps fell below the threshold

        for idx, (n_in, n_out) in enumerate(test_pairs):
            total_needed = n_in + n_out
            if n_ctx > 0 and total_needed > n_ctx:
                print(f"\n[SKIP] {format_size(n_in)} in + {format_size(n_out)} out = "
                      f"{total_needed} > ctx {n_ctx}")
                skip_result = make_skip_result(n_in, n_out,
                                               f"Exceeds ctx ({n_ctx})")
                # Use warmup-time values; no need to spawn PowerShell for a skipped test.
                inf_idx_s = _find_inference_gpu_index(sys_info.get("gpus", []))
                gpu_s = sys_info["gpus"][inf_idx_s] if sys_info.get("gpus") else {}
                skip_result["system_ram_used_gb"] = sys_info.get("system_ram_used_gb", 0)
                skip_result["gpu_vram_used_mb"] = gpu_s.get("vram_used_mb", 0)
                skip_result["_pos"] = idx
                all_results.append(skip_result)
                continue

            serial_skip_from_n_in = None
            serial_skip_reason = None
            if serial_timeout_n_in is not None and n_in >= serial_timeout_n_in:
                serial_skip_from_n_in = serial_timeout_n_in
                serial_skip_reason = f"输入 >= {format_size(serial_timeout_n_in)} 此前已超时"
            elif (args.skip_slow_decode and serial_slow_decode_n_in is not None
                  and n_in >= serial_slow_decode_n_in):
                serial_skip_from_n_in = serial_slow_decode_n_in
                serial_skip_reason = (f"输入 >= {format_size(serial_slow_decode_n_in)} 此前解码速度 < "
                                      f"{args.min_decode_tps:.1f} tok/s")
            if serial_skip_reason is not None:
                print(f"[SKIP] {format_size(n_in)} in -> {format_size(n_out)} out "
                      f"({serial_skip_reason}，预计同样)")
                skip_result = make_skip_result(n_in, n_out, serial_skip_reason)
                inf_idx_s = _find_inference_gpu_index(sys_info.get("gpus", []))
                gpu_s = sys_info["gpus"][inf_idx_s] if sys_info.get("gpus") else {}
                skip_result["system_ram_used_gb"] = sys_info.get("system_ram_used_gb", 0)
                skip_result["gpu_vram_used_mb"] = gpu_s.get("vram_used_mb", 0)
                skip_result["_pos"] = idx
                all_results.append(skip_result)
                continue

            for rep in range(args.repeat):
                if rep > 0 and args.cool_down > 0:
                    print(f"  [冷却等待 {args.cool_down}s ...]")
                    time.sleep(args.cool_down)
                tag = f" (run {rep + 1}/{args.repeat})" if args.repeat > 1 else ""
                print(f"\n[{idx + 1}/{len(test_pairs)}] "
                      f"{format_size(n_in)} in -> {format_size(n_out)} out{tag}")

                # Build save path for prompt if requested
                prompt_save_path = None
                if args.save_prompts:
                    os.makedirs(args.save_prompts, exist_ok=True)
                    prompt_save_path = os.path.join(
                        args.save_prompts,
                        f"prompt_{idx + 1}_{format_size(n_in)}in_{format_size(n_out)}out"
                        f"{f'_r{rep + 1}' if args.repeat > 1 else ''}.txt")

                monitor = PeakMemoryMonitor(sys_info)
                monitor.start()
                result = run_benchmark(base_url, n_in, n_out, token_cache, corpus_tokens,
                                       corpus_offset=0 if args.same_prompt else rep * n_in,
                                       save_prompt_path=prompt_save_path,
                                       timeout_multiplier=args.timeout_multiplier)
                monitor.stop()
                mem_snap = get_memory_snapshot(sys_info)
                peak_ram, peak_vram = monitor.peak_with_final(mem_snap)
                result["system_ram_used_gb"] = peak_ram
                result["gpu_vram_used_mb"]   = peak_vram
                result["_pos"] = idx

                if result.get("error"):
                    print(f"  ERROR: {result['error']}")
                else:
                    print(f"  Prefill : {result['prompt_per_second']:.2f} t/s "
                          f"({result['prompt_per_token_ms']:.3f} ms/t, "
                          f"{result['prompt_n']} tokens in {result['prompt_ms']:.0f}ms)")
                    print(f"  Decode  : {result['predicted_per_second']:.2f} t/s "
                          f"({result['predicted_per_token_ms']:.3f} ms/t, "
                          f"{result['predicted_n']} tokens in {result['predicted_ms']:.0f}ms)")
                    draft_n = result.get("draft_n", 0)
                    if draft_n > 0:
                        draft_accepted = result.get("draft_n_accepted", 0)
                        print(f"  Accept  : {draft_accepted / draft_n:.5f} "
                              f"({draft_accepted}/{draft_n})")
                    print(f"  Total   : {result['total_time_s']:.2f}s")
                    print(f"  SysRAM  : {peak_ram:.1f} GB | "
                          f"GPU VRAM: {peak_vram:.0f} MB "
                          f"({peak_vram / 1024:.1f} GB)")

                all_results.append(result)

                if _is_timeout_error(result.get("error")):
                    if serial_timeout_n_in is None or n_in < serial_timeout_n_in:
                        serial_timeout_n_in = n_in
                    if args.repeat > 1 and rep < args.repeat - 1:
                        print(f"  [客户端超时，跳过剩余 {args.repeat - 1 - rep} 次重复]")
                    break
                elif (args.skip_slow_decode and not result.get("error")
                      and 0 < result.get("predicted_per_second", 0) < args.min_decode_tps):
                    if serial_slow_decode_n_in is None or n_in < serial_slow_decode_n_in:
                        serial_slow_decode_n_in = n_in
                    if args.repeat > 1 and rep < args.repeat - 1:
                        print(f"  [解码速度 {result['predicted_per_second']:.2f} tok/s < "
                              f"{args.min_decode_tps:.1f} tok/s，跳过剩余 {args.repeat - 1 - rep} 次重复]")
                    break

        # ---- Average repeated runs ----
        if args.repeat > 1:
            all_results = average_results(all_results, args.repeat)

    # ==== Concurrent Benchmark ====
    concurrent_results: list = []
    if args.concurrent:
        print()
        print("=" * 65)
        print("  Running Concurrent Benchmark")
        print("=" * 65)
        print()
        print("  提示: 并发数 N 需要服务器以 --parallel N 启动")
        print("        例如: llama-server ... --parallel 4")
        print()
        total_slots = model_info.get("total_slots") or 0

        for n_concurrent in sorted(set(args.concurrent)):
            # Extra requests would just queue behind busy slots: TTFT then includes the wait
            # and "aggregate throughput" ends up below single-stream, so don't record it.
            if total_slots and n_concurrent > total_slots:
                reason = (f"服务端只有 {total_slots} 个槽 (-np {total_slots})，"
                          f"并发 {n_concurrent} 的请求会排队")
                print(f"\n[SKIP][concurrent={n_concurrent}] {reason}")
                for n_in, n_out in test_pairs:
                    concurrent_results.append({
                        "n_concurrent": n_concurrent,
                        "n_input": n_in, "n_output": n_out,
                        "input_label": format_size(n_in), "output_label": format_size(n_out),
                        "error": reason,
                    })
                continue

            # ---- Per-concurrency warmup (discarded) ----
            # First batched=N forward triggers Vulkan/CUDA pipeline
            # specialization for that batch shape and initializes the server's
            # multi-slot scheduler state. Without this, the first real test
            # at a new concurrency level is often ~2x slower (scheduler falls
            # back to serial mode during pipeline compilation).
            print(f"\n[concurrent={n_concurrent}] Warmup ({n_concurrent} × 256 in, 32 out, discarded)...")
            try:
                for slot_id in range(n_concurrent):
                    erase_slot(base_url, slot_id)
                time.sleep(0.3)
                _ = run_concurrent_benchmark(
                    base_url, 256, 32, n_concurrent,
                    token_cache, corpus_tokens,
                    timeout_multiplier=args.timeout_multiplier,
                )
                # Erase warmup tokens so they don't pollute the real tests
                for slot_id in range(n_concurrent):
                    erase_slot(base_url, slot_id)
                time.sleep(0.3)
                print(f"[concurrent={n_concurrent}] Warmup done.")
            except Exception as e:
                print(f"[concurrent={n_concurrent}] Warmup failed (non-fatal): {e}")

            conc_timeout_n_in = None  # smallest n_in whose run hit a client timeout at this concurrency
            conc_slow_decode_n_in = None  # smallest n_in whose decode tps fell below the threshold

            for idx, (n_in, n_out) in enumerate(test_pairs):
                total_needed = n_in + n_out
                if n_ctx > 0 and total_needed > n_ctx:
                    print(f"\n[SKIP][concurrent={n_concurrent}] "
                          f"{format_size(n_in)} in + {format_size(n_out)} out "
                          f"> ctx {n_ctx}")
                    concurrent_results.append({
                        "n_concurrent": n_concurrent,
                        "n_input": n_in, "n_output": n_out,
                        "input_label": format_size(n_in), "output_label": format_size(n_out),
                        "error": f"Exceeds ctx ({n_ctx})",
                    })
                    continue

                conc_skip_from_n_in = None
                conc_skip_reason = None
                if conc_timeout_n_in is not None and n_in >= conc_timeout_n_in:
                    conc_skip_from_n_in = conc_timeout_n_in
                    conc_skip_reason = f"输入 >= {format_size(conc_timeout_n_in)} 此前已超时"
                elif (args.skip_slow_decode and conc_slow_decode_n_in is not None
                      and n_in >= conc_slow_decode_n_in):
                    conc_skip_from_n_in = conc_slow_decode_n_in
                    conc_skip_reason = (f"输入 >= {format_size(conc_slow_decode_n_in)} 此前解码速度 < "
                                        f"{args.min_decode_tps:.1f} tok/s")
                if conc_skip_reason is not None:
                    print(f"[SKIP][concurrent={n_concurrent}] "
                          f"{format_size(n_in)} in -> {format_size(n_out)} out "
                          f"({conc_skip_reason}，预计同样)")
                    concurrent_results.append({
                        "n_concurrent": n_concurrent,
                        "n_input": n_in, "n_output": n_out,
                        "input_label": format_size(n_in), "output_label": format_size(n_out),
                        "error": conc_skip_reason,
                    })
                    continue

                rep_results = []
                for rep in range(args.repeat):
                    if rep > 0 and args.cool_down > 0:
                        print(f"  [冷却等待 {args.cool_down}s ...]")
                        time.sleep(args.cool_down)
                    tag = f" (run {rep + 1}/{args.repeat})" if args.repeat > 1 else ""
                    print(f"\n[concurrent={n_concurrent}][{idx+1}/{len(test_pairs)}] "
                          f"{format_size(n_in)} in -> {format_size(n_out)} out{tag}")

                    monitor = PeakMemoryMonitor(sys_info)
                    monitor.start()
                    result = run_concurrent_benchmark(
                        base_url, n_in, n_out, n_concurrent,
                        token_cache, corpus_tokens,
                        timeout_multiplier=args.timeout_multiplier,
                    )
                    monitor.stop()

                    # Capture memory snapshot right after the concurrent run and
                    # merge with background peak to get the true maximum.
                    mem_snap = get_memory_snapshot(sys_info)
                    peak_ram, peak_vram = monitor.peak_with_final(mem_snap)
                    result["system_ram_used_gb"] = peak_ram
                    result["gpu_vram_used_mb"]   = peak_vram

                    if result.get("error") and not result.get("tasks_ok"):
                        print(f"  ERROR: {result['error']}")
                    else:
                        print(f"  聚合吞吐   : {result['aggregate_tps']:.2f} tok/s  "
                              f"(共 {result['total_tokens_generated']} tokens / "
                              f"{result['wall_time_s']:.2f}s 墙钟)")
                        print(f"  平均 TTFT  : {result['avg_ttft_s']:.3f}s  "
                              f"最大 TTFT: {result['max_ttft_s']:.3f}s")
                        print(f"  平均客户端 TPS : {result['avg_client_tps']:.2f} tok/s/slot  "
                              f"平均服务端解码 TPS: {result['avg_server_decode_tps']:.2f} tok/s/slot")
                        print(f"  成功/总数  : {result['tasks_ok']}/{result['n_concurrent']}")
                        print(f"  SysRAM    : {peak_ram:.1f} GB | "
                              f"GPU VRAM: {peak_vram:.0f} MB "
                              f"({peak_vram / 1024:.1f} GB)")
                        # Per-task detail
                        for t in result.get("task_results", []):
                            if t.get("error"):
                                print(f"    Task {t['task_id']}: ERROR {t['error']}")
                            else:
                                ttft_str = f"{t['ttft_s']:.3f}s" if t["ttft_s"] is not None else "N/A"
                                print(f"    Task {t['task_id']:>2}: "
                                      f"TTFT={ttft_str:>9}  "
                                      f"客户端解码TPS={t['client_decode_tps']:>6.2f}  "
                                      f"客户端TPS={t['client_tps']:>6.2f}  "
                                      f"服务端解码TPS={t['server_decode_tps']:>6.2f}  "
                                      f"总耗时={t['total_time_s']:>8.3f}s")

                    rep_results.append(result)

                    if _concurrent_result_timed_out(result):
                        if conc_timeout_n_in is None or n_in < conc_timeout_n_in:
                            conc_timeout_n_in = n_in
                        if args.repeat > 1 and rep < args.repeat - 1:
                            print(f"  [客户端超时，跳过剩余 {args.repeat - 1 - rep} 次重复]")
                        break
                    elif (args.skip_slow_decode and not (result.get("error") and not result.get("tasks_ok"))
                          and 0 < result.get("avg_server_decode_tps", 0) < args.min_decode_tps):
                        if conc_slow_decode_n_in is None or n_in < conc_slow_decode_n_in:
                            conc_slow_decode_n_in = n_in
                        if args.repeat > 1 and rep < args.repeat - 1:
                            print(f"  [平均服务端解码 {result['avg_server_decode_tps']:.2f} tok/s < "
                                  f"{args.min_decode_tps:.1f} tok/s，跳过剩余 {args.repeat - 1 - rep} 次重复]")
                        break

                # Average repeated runs and print summary
                if args.repeat > 1:
                    result = _average_concurrent_results(rep_results)
                    if not (result.get("error") and not result.get("tasks_ok")):
                        print(f"\n  [平均 {args.repeat} 次]")
                        print(f"  聚合吞吐   : {result['aggregate_tps']:.2f} tok/s  "
                              f"(共 {result['total_tokens_generated']} tokens avg / "
                              f"{result['wall_time_s']:.2f}s 墙钟)")
                        print(f"  平均 TTFT  : {result['avg_ttft_s']:.3f}s  "
                              f"最大 TTFT: {result['max_ttft_s']:.3f}s")
                        print(f"  平均客户端 TPS : {result['avg_client_tps']:.2f} tok/s/slot  "
                              f"平均服务端解码 TPS: {result['avg_server_decode_tps']:.2f} tok/s/slot")
                else:
                    result = rep_results[0]

                concurrent_results.append(result)

    # ---- Save results ----
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_base = os.path.splitext(os.path.basename(model_path))[0] if model_path != "Unknown" else "unknown"
    os.makedirs(args.report_dir, exist_ok=True)

    csv_path = None
    html_path = None
    serial_results = all_results if not args.concurrent_only else []

    # Serial (并发数=1) and concurrent rows share one CSV; per-task detail is HTML-only.
    if serial_results or concurrent_results:
        csv_path = os.path.join(args.report_dir, f"{args.output}_{model_base}_{ts}.csv")
        save_csv(
            serial_results, concurrent_results, csv_path, sys_info, model_info,
            spec_type=args.spec_type,
            spec_draft_n_max=args.spec_draft_n_max,
            version_tag=args.version_tag,
        )

    if serial_results:
        html_path = os.path.join(args.report_dir, f"{args.output}_{model_base}_{ts}.html")
        save_html(all_results, html_path, model_info, sys_info)

    # ---- Save concurrent results (if any) ----
    if concurrent_results:
        # Append concurrent section to HTML only if a serial HTML was generated
        if html_path:
            _append_concurrent_html(html_path, concurrent_results)
        else:
            # Generate a standalone HTML for concurrent-only runs
            html_path = os.path.join(
                args.report_dir, f"{args.output}_{model_base}_{ts}.html")
            # Create a minimal HTML shell then inject the concurrent section
            with open(html_path, "w", encoding="utf-8") as _f:
                _f.write(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>LLM Concurrent Benchmark - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</title>
<style>
  body {{ font-family:'Segoe UI',Tahoma,Geneva,Verdana,sans-serif; margin:20px auto; max-width:1600px; background:#f5f5f5; color:#333; }}
  h1 {{ color:#1a237e; border-bottom:3px solid #3f51b5; padding-bottom:10px; }}
  h2 {{ color:#283593; margin-top:30px; }}
  .info {{ background:#e8eaf6; padding:15px; border-radius:8px; margin:15px 0; }}
  .info p {{ margin:5px 0; }}
  table {{ border-collapse:collapse; width:100%; background:white; border-radius:8px; overflow:hidden; box-shadow:0 2px 8px rgba(0,0,0,.1); margin:15px 0; }}
  th {{ background:#87CEEB; color:#333; padding:12px 15px; text-align:right; font-weight:600; }}
  th:first-child {{ text-align:left; }}
  td {{ padding:10px 15px; border-bottom:1px solid #e0e0e0; text-align:right; }}
  td:first-child {{ text-align:left; font-weight:600; }}
  tr:nth-child(even) {{ background:#fafafa; }}
  tr:hover {{ background:#e8eaf6; }}
  .error {{ color:#d32f2f; font-weight:bold; }}
  .speed {{ color:#1b5e20; font-weight:bold; font-size:1.05em; }}
  footer {{ margin-top:30px; color:#666; font-size:.9em; }}
</style>
</head>
<body>
<h1>LLM Concurrent Benchmark Results (llama.cpp)</h1>
<h2>System Information</h2>
<div class="info">
  <p><strong>OS:</strong> {sys_info['os']}</p>
  <p><strong>CPU:</strong> {sys_info['cpu']}</p>
  <p><strong>System RAM:</strong> {sys_info['system_ram_total_gb']:.1f} GB total, {sys_info['system_ram_used_gb']:.1f} GB used</p>
  <p><strong>llama.cpp:</strong> {llama_ver}</p>
{''.join(f'  <p><strong>GPU {i}:</strong> {g["name"]} | VRAM: {str(round(g["vram_mb"]/1024,1))+" GB" if g["vram_mb"]>0 else "N/A"}{" | Used: "+str(round(g.get("vram_used_mb",0)/1024,1))+" GB" if g.get("vram_used_mb",0)>0 else ""} | Driver: {g["driver_version"]}</p>'+chr(10) for i,g in enumerate(sys_info.get('gpus',[])))}
</div>
</body>
</html>""")
            _append_concurrent_html(html_path, concurrent_results)

    # ---- Print summary ----
    print()
    print("=" * 65)
    print("  Summary")
    print("=" * 65)

    model_name_short = os.path.basename(model_path) if model_path != "Unknown" else "Unknown"
    inf_idx = _find_inference_gpu_index(sys_info.get("gpus", []))
    gpu0 = sys_info["gpus"][inf_idx] if sys_info.get("gpus") else {}
    gpu0_used = gpu0.get('vram_used_mb', 0)
    gpu0_used_str = f"{gpu0_used / 1024:.1f} GB" if gpu0_used > 0 else "N/A"
    print(f"\n  Model    : {model_name_short}")
    if llama_ver:
        print(f"  llama.cpp: {llama_ver}")
    print(f"  GPU      : {gpu0.get('name', 'Unknown')}")
    print(f"  显存统计 : {vram_method_desc(sys_info)}")
    spec_desc = spec_decode_desc(
        args.spec_type, args.spec_draft_n_max,
        any(r.get("draft_n", 0) > 0 for r in [*all_results, *concurrent_results]))
    if spec_desc:
        print(f"  投机解码 : {spec_desc}")

    # ---- Serial benchmark summary (only when serial tests were run) ----
    if not args.concurrent_only:
        ok_results = [r for r in all_results if not r.get("error")]
        has_draft = any(r.get("draft_n", 0) > 0 for r in ok_results)

        if ok_results:
            if has_draft:
                print(f"\n  {'Input':>7} -> {'Output':<7}  {'TTFT (s)':>12}  {'Prefill t/s':>12}  {'Decode t/s':>12}  {'Accept Rate':>14}  {'Total':>8}  {'GPU显存(GB)':>12}  {'内存(GB)':>10}")
                print(f"  {'-'*7}    {'-'*7}  {'-'*12}  {'-'*12}  {'-'*12}  {'-'*14}  {'-'*8}  {'-'*12}  {'-'*10}")
            else:
                print(f"\n  {'Input':>7} -> {'Output':<7}  {'TTFT (s)':>12}  {'Prefill t/s':>12}  {'Decode t/s':>12}  {'Total':>8}  {'GPU显存(GB)':>12}  {'内存(GB)':>10}")
                print(f"  {'-'*7}    {'-'*7}  {'-'*12}  {'-'*12}  {'-'*12}  {'-'*8}  {'-'*12}  {'-'*10}")
            for r in ok_results:
                ttft_s = r['prompt_ms'] / 1000
                draft_n = r.get('draft_n', 0)
                draft_n_accepted = r.get('draft_n_accepted', 0)
                prefill_tps = r['tokens_evaluated'] / ttft_s if ttft_s > 0 else 0
                vram_mb = r.get("gpu_vram_used_mb", gpu0.get("vram_used_mb", 0))
                vram_gb_str = f"{vram_mb / 1024:.1f}" if vram_mb > 0 else "N/A"
                ram_used = r.get("system_ram_used_gb", sys_info.get("system_ram_used_gb", 0))
                if has_draft:
                    accept_str = f"{draft_n_accepted / draft_n:.3f}" if draft_n > 0 else "N/A"
                    print(f"  {r['input_label']:>7} -> {r['output_label']:<7}  "
                          f"{ttft_s:>12.2f}  "
                          f"{prefill_tps:>12.2f}  "
                          f"{r['predicted_per_second']:>12.2f}  "
                          f"{accept_str:>14}  "
                          f"{r['total_time_s']:>7.2f}s  "
                          f"{vram_gb_str:>12}  "
                          f"{ram_used:>10.1f}")
                else:
                    print(f"  {r['input_label']:>7} -> {r['output_label']:<7}  "
                          f"{ttft_s:>12.2f}  "
                          f"{prefill_tps:>12.2f}  "
                          f"{r['predicted_per_second']:>12.2f}  "
                          f"{r['total_time_s']:>7.2f}s  "
                          f"{vram_gb_str:>12}  "
                          f"{ram_used:>10.1f}")

        if csv_path and not concurrent_results:
            print(f"\n  CSV : {os.path.abspath(csv_path)}")
        if html_path and not concurrent_results:
            print(f"  HTML: {os.path.abspath(html_path)}")

    # ---- Concurrent benchmark summary (only when concurrent tests were run) ----
    if concurrent_results:
        ok_conc = [r for r in concurrent_results if not (r.get("error") and not r.get("tasks_ok"))]
        if ok_conc:
            print(f"\n  {_cjk_rjust('并发数', 6)}  {_cjk_rjust('输入', 7)} -> {_cjk_ljust('输出', 7)}  "
                  f"{_cjk_rjust('平均TTFT(s)', 12)}  {_cjk_rjust('客户端解码TPS', 14)}  "
                  f"{_cjk_rjust('服务端解码TPS', 14)}  {_cjk_rjust('聚合吞吐(tok/s)', 16)}")
            print(f"  {'-'*6}  {'-'*7}    {'-'*7}  "
                  f"{'-'*12}  {'-'*14}  {'-'*14}  {'-'*16}")
            for r in ok_conc:
                ttft_str = f"{r['avg_ttft_s']:.3f}" if r.get("avg_ttft_s") is not None else "N/A"
                print(f"  {r['n_concurrent']:>6}  "
                      f"{r['input_label']:>7} -> {r['output_label']:<7}  "
                      f"{ttft_str:>12}  "
                      f"{r['avg_client_decode_tps']:>14.2f}  "
                      f"{r['avg_server_decode_tps']:>14.2f}  "
                      f"{r['aggregate_tps']:>16.2f}")

        print(f"\n  CSV  : {os.path.abspath(csv_path)}")
        print(f"  HTML : {os.path.abspath(html_path)}")

    print()


if __name__ == "__main__":
    main()
