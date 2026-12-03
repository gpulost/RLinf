"""World initialization schedules used by the independent World runner."""

WORLD_INIT_MODES = ("parallel_rank", "staggered_world")
WORLD_COUNT = 16
WORLD_LAUNCH_INTERVAL_SECONDS = 7.5


def world_launch_deadline(start_time, world_id, mode):
    if mode == "parallel_rank":
        return start_time
    if mode == "staggered_world":
        return start_time + WORLD_LAUNCH_INTERVAL_SECONDS * world_id
    raise ValueError(f"unknown World initialization mode: {mode}")
