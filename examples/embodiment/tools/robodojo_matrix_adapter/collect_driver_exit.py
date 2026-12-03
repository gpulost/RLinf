# Copyright 2026 The RLinf Authors.

"""Preserve driver exit diagnostics before its private Ray session is discarded."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def sample_compute_pids():
    cmd = ["nvidia-smi"]
    if os.environ.get("SFT80000_SMOKE") == "1":
        cmd += ["-i", os.environ["SFT80000_SMOKE_GPU"]]
    cmd += ["--query-compute-apps=pid", "--format=csv,noheader,nounits"]
    result = subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=10)
    return [int(pid) for pid in result.stdout.split()]


def collect(out, tmp, driver_exit):
    ray_logs = out / "ray-native-logs"
    ray_logs.mkdir(exist_ok=True)
    saved = set()
    for parent in (tmp, tmp / "ray"):
        candidates = [parent / "session_latest", *sorted(parent.glob("session_*"))]
        for session in candidates:
            source = (session / "logs").resolve()
            if source in saved or not source.is_dir():
                continue
            # Also retain preceding sessions if another library redialed Ray during cleanup.
            destination = ray_logs if not saved else ray_logs / source.parent.name
            destination.mkdir(exist_ok=True)
            saved.add(source)
            for pattern in ("python-core-driver-*", "raylet.*", "gcs_server.*", "worker-*.err"):
                for log in source.glob(pattern):
                    if log.is_file():
                        shutil.copyfile(log, destination / log.name)
    samples = []
    deadline = time.monotonic() + 30
    error = None
    while True:
        try:
            pids = sample_compute_pids()
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            error = str(exc)
            break
        samples.append({"time_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(), "pids": pids})
        if not pids or time.monotonic() >= deadline:
            break
        time.sleep(1)
    evidence = {"driver_exit": driver_exit, "samples": samples, "query_error": error,
                "ray_native_files": sorted(str(p.relative_to(ray_logs)) for p in ray_logs.rglob("*") if p.is_file())}
    (out / "driver-exit.json").write_text(json.dumps(evidence, indent=2) + "\n")
    # Keep the original signal or failure code when cleanup is also incomplete.
    if driver_exit != 0:
        return driver_exit
    return 0 if samples and not samples[-1]["pids"] and error is None else 4


if __name__ == "__main__":
    sys.exit(collect(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])))
