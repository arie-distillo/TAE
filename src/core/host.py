"""
core/host.py — what machine TAE is running on.

On Railway the CPU model is not chosen by the service, and the container's limits
(cgroup) differ from what os.cpu_count() reports, so TAE logs both at startup.
Used by main.py (startup line) and tools/railway_bench.py.  Linux reads /proc and
/sys/fs/cgroup; elsewhere the fields are None.
"""

from __future__ import annotations

import os
import platform
from pathlib import Path

_BF16_FLAGS = ("avx512_bf16", "amx_bf16")


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return None


def cpu_flags() -> set[str]:
    """Flags of the first CPU in /proc/cpuinfo (empty set off Linux)."""
    text = _read("/proc/cpuinfo") or ""
    for line in text.splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return set()


def cpu_has_fast_bf16(flags: set[str] | None = None) -> bool:
    """True when the CPU computes bfloat16 natively (AVX512-BF16 or AMX)."""
    flags = cpu_flags() if flags is None else flags
    return any(f in flags for f in _BF16_FLAGS)


def cpu_model() -> str:
    text = _read("/proc/cpuinfo") or ""
    for line in text.splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def cgroup_cpus(text: str | None = None) -> float | None:
    """CPUs allowed by the cgroup v2 quota ("max 100000" = unlimited → None)."""
    text = _read("/sys/fs/cgroup/cpu.max") if text is None else text
    if not text:
        return None
    quota, _, period = text.strip().partition(" ")
    if quota == "max" or not period:
        return None
    return round(int(quota) / int(period), 2)


def cgroup_memory_gb(text: str | None = None) -> float | None:
    """Memory limit of the cgroup v2 in GB ("max" = unlimited → None)."""
    text = _read("/sys/fs/cgroup/memory.max") if text is None else text
    if not text or text.strip() == "max":
        return None
    return round(int(text.strip()) / 1e9, 2)


def host_report() -> dict:
    flags = cpu_flags()
    return {
        "cpu_model":     cpu_model(),
        "cpus_visible":  os.cpu_count(),
        "cpus_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cgroup_cpus":   cgroup_cpus(),
        "cgroup_mem_gb": cgroup_memory_gb(),
        "native_bf16":   cpu_has_fast_bf16(flags),
        "amx":           "amx_bf16" in flags,
        "avx512_bf16":   "avx512_bf16" in flags,
        "avx512f":       "avx512f" in flags,
        "railway":       bool(os.environ.get("RAILWAY_ENVIRONMENT_NAME")),
    }


def host_summary() -> str:
    """One log line, e.g. 'Intel Xeon Platinum 8581C | 8 vCPU (host 192) | 8.0 GB | bf16 native (AMX)'."""
    r = host_report()
    cpus = r["cgroup_cpus"] or r["cpus_affinity"] or r["cpus_visible"]
    cpu_txt = f"{cpus:g} vCPU" if isinstance(cpus, (int, float)) else "? vCPU"
    if r["cpus_visible"] and cpus and r["cpus_visible"] != cpus:
        cpu_txt += f" (host {r['cpus_visible']})"
    mem_txt = f"{r['cgroup_mem_gb']:g} GB limit" if r["cgroup_mem_gb"] else "no memory limit"
    if r["native_bf16"]:
        bf = "bf16 native (" + ("AMX" if r["amx"] else "AVX512-BF16") + ")"
    else:
        bf = "no native bf16" + (" (AVX-512)" if r["avx512f"] else "")
    return f"{r['cpu_model']} | {cpu_txt} | {mem_txt} | {bf}"
