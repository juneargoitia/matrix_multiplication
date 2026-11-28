from __future__ import annotations

import platform
import shutil
import subprocess
from typing import Any, Dict

import psutil

try:
    import pyspark
except ImportError:
    pyspark = None


def get_java_version() -> str:
    if shutil.which("java") is None:
        return "not_found"
    try:
        proc = subprocess.run(
            ["java", "-version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        output = (proc.stderr or proc.stdout or "").strip()
        return output.splitlines()[0] if output else "unknown"
    except Exception as exc:  # pragma: no cover
        return f"error: {exc}"


def collect_system_info() -> Dict[str, Any]:
    vm = psutil.virtual_memory()
    physical_cores = psutil.cpu_count(logical=False)
    logical_cores = psutil.cpu_count(logical=True)

    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "physical_cores": physical_cores if physical_cores is not None else -1,
        "logical_cores": logical_cores if logical_cores is not None else -1,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "python_version": platform.python_version(),
        "pyspark_version": pyspark.__version__ if pyspark is not None else "not_installed",
        "java_version": get_java_version(),
    }