"""Launch eight independent rank drivers on one node and monitor completion."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from r07_initialization import (WORLD_COUNT, WORLD_INIT_MODES,
                                WORLD_LAUNCH_INTERVAL_SECONDS, world_launch_deadline)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--world-init-mode", choices=WORLD_INIT_MODES, default="staggered_world")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    start_time = time.monotonic() + 90
    interval = WORLD_LAUNCH_INTERVAL_SECONDS if args.world_init_mode == "staggered_world" else 0.0
    (output / "schedule.json").write_text(json.dumps({
        "start_monotonic": start_time, "world_init_mode": args.world_init_mode,
        "interval_seconds": interval,
        "last_launch_offset_seconds": interval * (WORLD_COUNT - 1),
        "world_launch_deadlines": [
            world_launch_deadline(start_time, world_id, args.world_init_mode)
            for world_id in range(WORLD_COUNT)
        ],
        "wait_for_local_first_world_ready": args.world_init_mode == "parallel_rank",
    }, indent=2) + "\n")
    workers = []
    try:
        for rank in range(8):
            directory = output / f"rank-{rank}"
            directory.mkdir()
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(rank)
            env["ROBODOJO_PERF_TRACE_DIR"] = str(directory / "phases")
            env["R06_ATTEMPT_DIR"] = str(directory)
            (directory / "phases").mkdir()
            log = (directory / "driver.log").open("w")
            command = [
                sys.executable, str(Path(__file__).with_name("r07_runner.py")),
                "--rank", str(rank), "--start-time", str(start_time),
                "--config", args.config, "--output", str(directory),
                "--world-init-mode", args.world_init_mode,
            ]
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            workers.append((rank, process, log))
        while True:
            statuses = {rank: process.poll() for rank, process, _ in workers}
            failures = {rank: status for rank, status in statuses.items()
                        if status is not None and status != 0}
            (output / "process-status.json").write_text(json.dumps({
                "time_monotonic": time.monotonic(), "rank_exit_codes": statuses,
            }, indent=2) + "\n")
            if failures:
                raise RuntimeError(f"rank failures: {failures}")
            if all(status is not None for status in statuses.values()):
                break
            time.sleep(2)
        (output / "complete.json").write_text(json.dumps({
            "finished_monotonic": time.monotonic(), "rank_exit_codes": statuses,
        }, indent=2) + "\n")
    finally:
        for _, process, _ in workers:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for _, process, log in workers:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            log.close()


if __name__ == "__main__":
    main()
