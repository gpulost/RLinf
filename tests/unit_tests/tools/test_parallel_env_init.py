"""Exercise rank grants and guard failures without starting Ray or Isaac."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys
from threading import Barrier
from types import SimpleNamespace

import pytest

ADAPTER = Path(__file__).resolve().parents[3] / "examples/embodiment/tools/robodojo_matrix_adapter"
sys.path.insert(0, str(ADAPTER))
from staggered_init import mark_rank_event, run_parallel_init, wait_for_grant


class Group:
    def __init__(self, fn):
        self.init_worker = fn


def handle(done=True):
    return SimpleNamespace(done=lambda: done, wait=lambda: None)


def test_parallel_grant_and_eight_workers_overlap(tmp_path):
    guard_samples = []
    guard = SimpleNamespace(sample=guard_samples.append)
    gates = tmp_path / "init-gates"
    barrier = Barrier(8)
    with ThreadPoolExecutor(max_workers=8) as pool:
        def worker(rank):
            wait_for_grant(tmp_path, rank, parallel=True)
            mark_rank_event(tmp_path, rank, "started")
            barrier.wait(timeout=5)
            mark_rank_event(tmp_path, rank, "constructed")
            mark_rank_event(tmp_path, rank, "ready")

        def launch():
            assert "after-model-load" in guard_samples
            assert json.loads((gates / "grant-all").read_text())["ranks"] == list(range(8))
            futures = [pool.submit(worker, rank) for rank in range(8)]
            return SimpleNamespace(done=lambda: all(f.done() for f in futures),
                                   wait=lambda: [f.result() for f in futures])
        run_parallel_init(tmp_path, Group(handle), Group(launch), 8, guard, rank_timeout_s=5, poll_s=.005)

    def markers(event):
        return [json.loads((gates / f"{event}-{r}").read_text()) for r in range(8)]
    started, ready = markers("started"), markers("ready")
    assert max(r["monotonic_ns"] for r in started) <= min(r["monotonic_ns"] for r in ready)
    assert all(datetime.fromisoformat(r["time_utc8"]).utcoffset().total_seconds() == 28800 for r in ready)
    assert json.loads((gates / "progress.json").read_text())["ready"] == list(range(8))
    assert {"model-load", "parallel-env-init", "after-parallel-env-init"} <= set(guard_samples)


@pytest.mark.parametrize("fault,exception", [
    ("guard_model", MemoryError), ("guard_env", MemoryError), ("env_timeout", TimeoutError),
    ("model_timeout", TimeoutError), ("worker_failure", RuntimeError), ("absent_markers", RuntimeError),
])
def test_parallel_gate_aborts(tmp_path, fault, exception):
    gates = tmp_path / "init-gates"
    def sample(phase):
        if (fault, phase) in {("guard_model", "model-load"), ("guard_env", "parallel-env-init")}:
            raise MemoryError()
    def env():
        if fault == "worker_failure":
            mark_rank_event(tmp_path, 2, "failed", error_type="TestError")
        return handle(done=fault != "env_timeout")
    with pytest.raises(exception):
        run_parallel_init(tmp_path, Group(lambda: handle(done=fault != "model_timeout")), Group(env),
                          8, SimpleNamespace(sample=sample), rank_timeout_s=.02, poll_s=.005)
    assert json.loads((gates / "abort").read_text())["error_type"] == exception.__name__
    if fault in {"guard_model", "model_timeout"}:
        assert not (gates / "grant-all").exists()
