"""Internal memory and system utility helpers for KernGraph."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
from typing import Any, Dict, Optional


def get_process_rss_bytes() -> Optional[int]:
    """Returns current process Resident Set Size (RSS) in bytes when measurable.

    Uses ``psutil`` if installed, falling back to OS-native APIs on Windows and Linux.
    Returns ``None`` if RSS cannot be measured on the current platform.
    """
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            psapi = ctypes.WinDLL("psapi")
            kernel32 = ctypes.WinDLL("kernel32")
            handle = kernel32.GetCurrentProcess()
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return int(counters.WorkingSetSize)
        except Exception:
            return None

    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            parts = fh.read().split()
            if len(parts) >= 2:
                pages = int(parts[1])
                return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        pass

    return None


def estimate_dict_bytes(mapping: Any) -> int:
    """Estimates shallow Python container memory for label/attribute registries."""
    if not mapping:
        return 0
    total = sys.getsizeof(mapping)
    if isinstance(mapping, dict):
        for k, v in mapping.items():
            total += sys.getsizeof(k) + sys.getsizeof(v)
    elif isinstance(mapping, list):
        for item in mapping:
            total += sys.getsizeof(item)
    return total


def show_versions() -> Dict[str, Optional[str]]:
    """Returns installed KernGraph, Python, OS, and optional ecosystem package versions."""
    from . import __version__

    info: Dict[str, Optional[str]] = {
        "kerngraph": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in ("numpy", "scipy", "pandas", "networkx", "plotly", "matplotlib", "psutil"):
        try:
            info[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            info[pkg] = None
    return info
