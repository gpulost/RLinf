# Copyright 2026 The RLinf Authors.

"""Drain rollout outputs until the producer has stopped and the driver closes the sink."""

import threading


_STOP = "__rlinf_robodojo_matrix_stop_sink__"


def start_sink(channel, counts, errors):
    def drain():
        try:
            while True:
                item = channel.get()
                if isinstance(item, str) and item == _STOP:
                    return
                name = type(item).__name__
                counts[name] = counts.get(name, 0) + 1
        except Exception as exc:
            errors.append(repr(exc))

    thread = threading.Thread(target=drain, name="robodojo-actor-sink", daemon=True)
    thread.start()
    return thread


def close_sink(channel, thread, errors):
    if channel is not None and thread.is_alive():
        channel.put(_STOP)
    thread.join(timeout=30)
    if thread.is_alive():
        raise RuntimeError("actor channel sink is still running after its close message")
    if errors:
        raise RuntimeError(f"actor channel sink failed: {errors}")


def run_cleanup(stages, primary, record):
    """Finish every stage and keep the original workload or first cleanup failure."""
    first_error = primary
    if primary is not None:
        record("workload_error", error_type=type(primary).__name__, detail=str(primary))
    for name, cleanup in stages:
        try:
            cleanup()
        except BaseException as error:
            record("cleanup_error", stage=name, error_type=type(error).__name__, detail=str(error))
            if first_error is None:
                first_error = error
            elif first_error is not error:
                first_error.add_note(f"Cleanup failed in {name}: {type(error).__name__}: {error}")
    if primary is None and first_error is not None:
        raise first_error
