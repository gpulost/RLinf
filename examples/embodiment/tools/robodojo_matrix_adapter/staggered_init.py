"""Optional serial rank initialization with a real cgroup-v2 pressure guard."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time


class CgroupGuard:
    """Observe actual cgroup usage, not a projected per-rank RSS estimate."""
    def __init__(self, output, *, root="/sys/fs/cgroup", limit_ratio=0.95):
        self.root = Path(root)
        self.output = Path(output)
        if not 0.80 <= limit_ratio < 1:
            raise ValueError("cgroup pressure limit must be in [0.80, 1)")
        self.limit_ratio = limit_ratio
        raw = (self.root / "memory.max").read_text().strip()
        if raw == "max":
            raise ValueError("staggered memory guard requires a finite cgroup limit")
        self.maximum = int(raw)
        if self.maximum <= 0:
            raise ValueError("invalid cgroup memory limit")

    def sample(self, phase, rank=None):
        current = int((self.root / "memory.current").read_text())
        stat = {}
        for line in (self.root / "memory.stat").read_text().splitlines():
            key, value = line.split()
            if key in ("anon", "file", "shmem", "inactive_file", "active_file"):
                stat[key] = int(value)
        events = {}
        for line in (self.root / "memory.events").read_text().splitlines():
            key, value = line.split()
            events[key] = int(value)
        row = {"time_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
               "phase": phase, "rank": rank, "current_bytes": current,
               "maximum_bytes": self.maximum, "limit_ratio": self.limit_ratio,
               "stat": stat, "events": events}
        with self.output.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if current >= self.maximum * self.limit_ratio:
            raise MemoryError(f"actual cgroup usage {current}/{self.maximum} exceeded pressure limit {self.limit_ratio}")
        return row


def grant_wait_timeout(rank_timeout_s, rank_count=8):
    """Budget for waiting in the queue, separate from each rank's own setup."""
    if rank_timeout_s <= 0 or rank_count <= 0:
        raise ValueError("rank timeout and count must be positive")
    return rank_timeout_s * rank_count + 300


def wait_for_grant(output, rank, *, timeout_s=3600):
    gates = Path(output) / "init-gates"
    deadline = time.monotonic() + timeout_s
    while True:
        if (gates / "abort").exists():
            raise RuntimeError("staggered initialization aborted")
        if (gates / f"grant-{rank}").exists():
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"rank {rank} did not receive initialization grant")
        time.sleep(1)


def mark_rank_ready(output, rank):
    (Path(output) / "init-gates" / f"ready-{rank}").write_text("ready\n")


def run_staggered_init(output, result, rank_count, guard, *, rank_timeout_s=3600):
    """Grant one rank at a time after the worker group's existing barrier."""
    gates = Path(output) / "init-gates"
    gates.mkdir(exist_ok=False)
    try:
        for rank in range(rank_count):
            guard.sample("before-rank", rank)
            (gates / f"grant-{rank}").write_text("grant\n")
            deadline = time.monotonic() + rank_timeout_s
            while not (gates / f"ready-{rank}").exists():
                guard.sample("initializing-rank", rank)
                if result.done():
                    result.wait()  # surface a worker error immediately
                    if not (gates / f"ready-{rank}").exists():
                        raise RuntimeError(f"worker init completed without rank {rank} marker")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"rank {rank} initialization exceeded its finite budget")
                time.sleep(2)
            guard.sample("after-rank", rank)
        result.wait()
    except BaseException:
        (gates / "abort").write_text("abort\n")
        raise
