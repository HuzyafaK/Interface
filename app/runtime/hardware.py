"""What machine is this, actually.

Everything downstream — how much context we can afford, which model to load,
whether to expect three seconds or thirty — is derived from these numbers rather
than from a default someone picked on a different computer.

Measured, never assumed, and never asked of the user.
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GPU:
    name: str
    vram_total_mb: int
    vram_free_mb: int
    vendor: str


@dataclass(frozen=True)
class Machine:
    gpu: GPU | None
    ram_total_mb: int
    ram_available_mb: int
    cpu_cores: int
    cpu_name: str
    os_name: str

    @property
    def accelerator(self) -> str:
        if self.gpu is None:
            return "cpu"
        return f"{self.gpu.vendor}:{self.gpu.vram_total_mb}"

    @property
    def vram_mb(self) -> int:
        return self.gpu.vram_total_mb if self.gpu else 0

    def fingerprint(self) -> str:
        """Changes when the hardware changes -- which is what invalidates a profile."""
        gpu = f"{self.gpu.name}/{self.gpu.vram_total_mb}" if self.gpu else "cpu-only"
        return f"{gpu}|{self.ram_total_mb // 1024}GB|{self.cpu_cores}c|{self.os_name}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fingerprint"] = self.fingerprint()
        return d


def _nvidia() -> GPU | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        # Multi-GPU: take the largest card, which is the one Ollama will pick.
        best = None
        for line in out.stdout.strip().splitlines():
            name, total, free = (p.strip() for p in line.split(","))
            gpu = GPU(name=name, vram_total_mb=int(float(total)),
                      vram_free_mb=int(float(free)), vendor="nvidia")
            if best is None or gpu.vram_total_mb > best.vram_total_mb:
                best = gpu
        return best
    except Exception:
        return None


def _apple_silicon() -> GPU | None:
    """Unified memory: the GPU can address most of system RAM, so it is reported
    as a GPU with a conservative share rather than as 'no GPU'."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    try:
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                   capture_output=True, text=True, timeout=5).stdout.strip())
        total_mb = total // (1024 * 1024)
        # macOS reserves roughly a quarter of unified memory from the GPU.
        usable = int(total_mb * 0.72)
        return GPU(name=f"Apple {platform.processor() or 'Silicon'}",
                   vram_total_mb=usable, vram_free_mb=usable, vendor="apple")
    except Exception:
        return None


def _amd() -> GPU | None:
    if not shutil.which("rocm-smi"):
        return None
    try:
        out = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--csv"],
                             capture_output=True, text=True, timeout=10)
        for line in out.stdout.splitlines():
            if "," in line and line.split(",")[0].startswith("card"):
                parts = line.split(",")
                total_mb = int(parts[1]) // (1024 * 1024)
                used_mb = int(parts[2]) // (1024 * 1024) if len(parts) > 2 else 0
                return GPU(name="AMD GPU", vram_total_mb=total_mb,
                           vram_free_mb=total_mb - used_mb, vendor="amd")
    except Exception:
        return None
    return None


def _windows_ram() -> tuple[int, int]:
    class _Status(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _Status()
    status.dwLength = ctypes.sizeof(_Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return (status.ullTotalPhys // (1024 ** 2), status.ullAvailPhys // (1024 ** 2))


def _posix_ram() -> tuple[int, int]:
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
            page = os.sysconf("SC_PAGE_SIZE")
            total = os.sysconf("SC_PHYS_PAGES") * page // (1024 ** 2)
            avail = total
            try:
                with open("/proc/meminfo") as fh:
                    for line in fh:
                        if line.startswith("MemAvailable:"):
                            avail = int(line.split()[1]) // 1024
                            break
            except OSError:
                pass
            return total, avail
    except Exception:
        pass
    return 0, 0


_cached: Machine | None = None


def detect(refresh: bool = False) -> Machine:
    """The machine, measured once and remembered.

    This shells out to `nvidia-smi` and reads system memory, which is cheap in
    isolation and not cheap when every page load, every status click and every
    poll of the calibration loop pays for it. The GPU in a computer does not
    change between two clicks.

    It is not cached forever by accident: `refresh=True` re-reads, recalibration
    uses it, and a profile carries the machine fingerprint that produced it — so
    hardware that really did change invalidates the measurements that depended
    on it rather than being silently trusted.
    """
    global _cached
    if _cached is not None and not refresh:
        return _cached
    _cached = _detect_now()
    return _cached


def _detect_now() -> Machine:
    gpu = _nvidia() or _apple_silicon() or _amd()
    total, avail = _windows_ram() if os.name == "nt" else _posix_ram()
    return Machine(
        gpu=gpu,
        ram_total_mb=total,
        ram_available_mb=avail,
        cpu_cores=os.cpu_count() or 4,
        cpu_name=(platform.processor() or platform.machine())[:80],
        os_name=f"{platform.system()} {platform.release()}",
    )


def describe(machine: Machine) -> str:
    """One honest sentence about this computer, in the user's terms."""
    if machine.gpu:
        return (
            f"{machine.gpu.name} with {machine.gpu.vram_total_mb / 1024:.0f} GB of video "
            f"memory, {machine.ram_total_mb / 1024:.0f} GB RAM, {machine.cpu_cores} cores"
        )
    return (
        f"No supported GPU detected — models will run on the CPU. "
        f"{machine.ram_total_mb / 1024:.0f} GB RAM, {machine.cpu_cores} cores"
    )
