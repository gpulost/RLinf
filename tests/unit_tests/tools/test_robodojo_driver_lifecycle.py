# Copyright 2026 The RLinf Authors.

import json
from pathlib import Path
import queue
import sys

import pytest


ADAPTER = Path(__file__).resolve().parents[3] / "examples/embodiment/tools/robodojo_matrix_adapter"
sys.path.insert(0, str(ADAPTER))
from actor_channel_sink import close_sink, start_sink
import collect_driver_exit


def test_join_consumes_prior_messages_and_preserves_none_as_data():
    channel = queue.Queue()
    counts, errors = {}, []
    thread = start_sink(channel, counts, errors)
    for message in ({"reward": 0}, None, "chunk"):
        channel.put(message)
    close_sink(channel, thread, errors)
    assert not thread.is_alive()
    assert counts == {"dict": 1, "NoneType": 1, "str": 1}


def test_receiver_exception_surfaces_during_close():
    class FailedChannel:
        def get(self):
            raise ValueError("broken transport")

    errors = []
    thread = start_sink(FailedChannel(), {}, errors)
    thread.join(timeout=2)
    with pytest.raises(RuntimeError, match="broken transport"):
        close_sink(FailedChannel(), thread, errors)


@pytest.mark.parametrize("driver_exit,remaining,error,expected", [
    (0, [], False, 0), (139, [], False, 139), (139, [42], False, 139),
    (0, [42], False, 4), (0, [], True, 4),
])
def test_exit_evidence_preserves_signal_and_requires_gpu_release(
    tmp_path, monkeypatch, driver_exit, remaining, error, expected
):
    source = tmp_path / "session_latest" / "logs"
    source.mkdir(parents=True)
    (source / "python-core-driver-test.log").write_text("driver log")
    def sample():
        if error:
            raise OSError("GPU query failed")
        return remaining
    monkeypatch.setattr(collect_driver_exit, "sample_compute_pids", sample)
    times = iter((0, 31))
    monkeypatch.setattr(collect_driver_exit.time, "monotonic", lambda: next(times))
    assert collect_driver_exit.collect(tmp_path, tmp_path, driver_exit) == expected
    result = json.loads((tmp_path / "driver-exit.json").read_text())
    assert result["driver_exit"] == driver_exit
    assert result["ray_native_files"] == ["python-core-driver-test.log"]


def test_cleanup_preserves_rlinf_signal_and_runs_remaining_stages():
    from actor_channel_sink import run_cleanup
    observed = []
    def fail():
        raise RuntimeError("secondary sink error")
    def capture(event, **data):
        observed.append((event, data))
    with pytest.raises(SystemExit) as caught:
        try:
            raise SystemExit(-1)
        finally:
            run_cleanup([("sink", fail), ("ray", lambda: observed.append(("shutdown", {})))],
                        sys.exc_info()[1], capture)
    assert caught.value.code == -1
    assert [event for event, _ in observed] == ["workload_error", "cleanup_error", "shutdown"]
    assert observed[1][1]["stage"] == "sink"


def test_cleanup_propagates_first_cleanup_failure_if_workload_succeeded():
    from actor_channel_sink import run_cleanup
    def fail(error):
        raise error
    with pytest.raises(ValueError, match="first") as caught:
        run_cleanup([("env", lambda: fail(ValueError("first"))),
                     ("sink", lambda: fail(RuntimeError("second")))], None, lambda *args, **kw: None)
    assert any("second" in note for note in caught.value.__notes__)


def test_preserve_native_log_from_an_earlier_ray_session(tmp_path, monkeypatch):
    for name in ("session_a", "session_b"):
        path = tmp_path / name / "logs"
        path.mkdir(parents=True)
        (path / "raylet.err").write_text(name)
    (tmp_path / "session_latest").symlink_to("session_b", target_is_directory=True)
    monkeypatch.setattr(collect_driver_exit, "sample_compute_pids", lambda: [])
    assert collect_driver_exit.collect(tmp_path, tmp_path, 0) == 0
    root = tmp_path / "ray-native-logs"
    assert (root / "raylet.err").read_text() == "session_b"
    assert (root / "session_a" / "raylet.err").read_text() == "session_a"
