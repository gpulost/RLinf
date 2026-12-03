"""Guard serial or parallel environment initialization using cgroup-v2 usage."""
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


def wait_for_grant(output, rank, *, timeout_s=3600, parallel=False):
    gates = Path(output) / "init-gates"
    deadline = time.monotonic() + timeout_s
    while True:
        if (gates / "abort").exists():
            raise RuntimeError("staggered initialization aborted")
        if (gates / f"grant-{rank}").exists() and (not parallel or (gates / "grant-all").exists()):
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

def _receipt(path, **fields):
    data = {"time_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "monotonic_ns": time.monotonic_ns(), **fields}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(path)


def mark_rank_event(output, rank, event, **details):
    """Publish a complete worker milestone even while the driver is polling."""
    _receipt(Path(output) / "init-gates" / f"{event}-{rank}",
             event=event, rank=rank, worker_pid=os.getpid(), **details)


def run_parallel_init(output, rollout, env, rank_count, guard, *, rank_timeout_s=3600, poll_s=2):
    """Load the policy, then release all post-collective environment ranks together."""
    if rank_count <= 0 or rank_timeout_s <= 0 or poll_s <= 0:
        raise ValueError("parallel initialization requires positive count, timeout and poll interval")
    gates = Path(output) / "init-gates"
    gates.mkdir(exist_ok=False)
    ranks = list(range(rank_count))

    def wait(result, phase):
        deadline = time.monotonic() + rank_timeout_s
        while True:
            guard.sample(phase)
            done = result.done()
            if phase == "parallel-env-init":
                state = {event: [r for r in ranks if (gates / f"{event}-{r}").exists()]
                         for event in ("waiting", "started", "constructed", "ready", "failed")}
                _receipt(gates / "progress.json", phase=phase, **state)
                if state["failed"]:
                    raise RuntimeError(f"environment initialization failed on ranks {state['failed']}")
            if done:
                result.wait()
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{phase} exceeded {rank_timeout_s}s")
            time.sleep(min(poll_s, max(0, deadline - time.monotonic())))

    try:
        guard.sample("before-model-load")
        wait(rollout.init_worker(), "model-load")
        guard.sample("after-model-load")
        # All rank grants become effective at the single atomic grant-all rename.
        for rank in ranks:
            _receipt(gates / f"grant-{rank}", rank=rank, effective_on="grant-all")
        _receipt(gates / "grant-all", ranks=ranks)
        wait(env.init_worker(), "parallel-env-init")
        for event in ("started", "ready"):
            missing = [r for r in ranks if not (gates / f"{event}-{r}").is_file()]
            if missing:
                raise RuntimeError(f"environment initialization returned without {event} for ranks {missing}")
        guard.sample("after-parallel-env-init")
    except BaseException as exc:
        _receipt(gates / "abort", error_type=type(exc).__name__)
        raise
