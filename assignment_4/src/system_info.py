from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from typing import Any, Dict, List, Optional
from urllib.error import URLError
from urllib.request import urlopen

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
    except Exception as exc:
        return f"error: {exc}"

def get_process_tree_rss_mb(root_pid: Optional[int] = None) -> Dict[str, Any]:
    pid = root_pid if root_pid is not None else os.getpid()
    total_rss_bytes = 0
    proc_count = 0
    matched_pids: List[int] = []

    try:
        root = psutil.Process(pid)
        procs = [root] + root.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        procs = []

    for p in procs:
        try:
            rss = p.memory_info().rss
            total_rss_bytes += rss
            proc_count += 1
            matched_pids.append(p.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    return {
        "rss_mb": round(total_rss_bytes / (1024**2), 2),
        "process_count": proc_count,
        "pids": matched_pids,
    }


def query_spark_rest_api(base_url: str = "http://localhost:4040") -> Optional[Dict[str, Any]]:
    try:
        with urlopen(f"{base_url}/api/v1/applications", timeout=1.0) as resp:
            apps = json.loads(resp.read().decode("utf-8"))
        if not apps:
            return None
        app_id = apps[0].get("id")
        if not app_id:
            return {"apps": apps}

        with urlopen(f"{base_url}/api/v1/applications/{app_id}/executors", timeout=1.0) as resp:
            executors = json.loads(resp.read().decode("utf-8"))
        with urlopen(f"{base_url}/api/v1/applications/{app_id}/stages", timeout=1.0) as resp:
            stages = json.loads(resp.read().decode("utf-8"))

        return {
            "app_id": app_id,
            "executors_count": len(executors),
            "stages_count": len(stages),
            "total_shuffle_read_bytes": sum(int(s.get("shuffleReadBytes", 0)) for s in stages),
            "total_shuffle_write_bytes": sum(int(s.get("shuffleWriteBytes", 0)) for s in stages),
        }
    except (URLError, TimeoutError, ValueError, OSError):
        return None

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