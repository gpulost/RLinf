"""Independent RoboDojo worlds with one policy owner per GPU.

This runner uses the same runtime and policy adapter as R06. It executes the
observation conversion and auto-reset contract locally instead of RLinf's
synchronous EnvWorker.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, TimeoutError as FutureTimeout
import hashlib
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback

from r07_initialization import WORLD_INIT_MODES, world_launch_deadline


def append_record(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, default=str) + "\n")
        stream.flush()


def convert_observations(observations):
    import numpy as np
    from PIL import Image

    def image(value):
        return np.array(Image.fromarray(np.asarray(value)).convert("RGB"))

    return {
        "main_images": np.stack([image(obs["full_image"]) for obs in observations]),
        "wrist_images": np.stack([
            np.stack([image(obs["left_wrist_image"]), image(obs["right_wrist_image"])])
            for obs in observations
        ]),
        "states": np.stack([np.asarray(obs["state"], dtype=np.float32) for obs in observations]),
        "task_descriptions": [obs["instruction"] for obs in observations],
    }


def world_loop(rank, world, start_time, config, output, requests, stopped, cold_capture_lock,
               world_init_mode="staggered_world", first_world_ready=None):
    world_id = rank + 8 * world
    output_file = output / f"world-{world_id:02d}.jsonl"
    env = None
    try:
        import numpy as np
        from robodojo_runtime.bridge import VectorEnv

        deadline = world_launch_deadline(start_time, world_id, world_init_mode)
        delay = deadline - time.monotonic()
        if delay > 0:
            stopped.wait(delay)
        if stopped.is_set():
            return
        local_config = dict(config)
        local_config["layout_rng_lane_offset"] = rank * 16 + world * 8
        local_config["save_dir"] = str(output / f"world-{world_id:02d}")
        if world_init_mode == "parallel_rank" and world == 1:
            if first_world_ready is None:
                raise ValueError("parallel_rank requires a first World readiness event")
            while not first_world_ready.wait(timeout=1):
                if stopped.is_set():
                    return
            if stopped.is_set():
                return
        append_record(output_file, {
            "event": "launch", "world": world_id, "rank": rank, "slot": world,
            "scheduled_monotonic": deadline, "actual_monotonic": time.monotonic(),
            "world_init_mode": world_init_mode,
        })
        env = VectorEnv(local_config, n_envs=8, env_seeds=list(range(8)))
        topology = env.world_topology()
        if len(topology) != 1 or topology[0]["lanes"] != 8:
            raise RuntimeError(f"unexpected world topology: {topology}")
        env.reset()
        # Independent world processes share one GPU. Serialize only the first
        # texture upload and RGB capture to avoid competing cold RTX contexts.
        with cold_capture_lock:
            observation = env.get_obs()
        append_record(output_file, {"event": "ready", "time_monotonic": time.monotonic(),
                                    "topology": topology})
        if world == 0 and first_world_ready is not None:
            first_world_ready.set()
        for decision in range(48):
            if stopped.is_set():
                return
            request = Future()
            requests.put((world_id, decision, convert_observations(observation), request))
            request_deadline = time.monotonic() + 1800
            while True:
                if stopped.is_set():
                    return
                try:
                    actions = request.result(timeout=1)
                    break
                except FutureTimeout:
                    if request.done():
                        raise
                    if time.monotonic() >= request_deadline:
                        raise TimeoutError("policy request exceeded 1800 seconds")
            start = time.monotonic()
            action_hash = hashlib.sha256(np.ascontiguousarray(actions).tobytes()).hexdigest()
            observation, rewards, terminated, truncated, infos = env.step(actions)
            truncated = np.asarray(truncated) & ~np.asarray(terminated)
            finished = np.asarray(terminated) | np.asarray(truncated)
            completed = [
                {"lane": lane, "success": bool(terminated[lane]),
                 "terminated": bool(terminated[lane]), "truncated": bool(truncated[lane]),
                 "info": infos[lane]}
                for lane in range(8) if finished[lane]
            ]
            executed = [int(info["executed_steps"]) for info in infos]
            if any(count < 0 or count > 50 for count in executed):
                raise RuntimeError(f"invalid executed action counts: {executed}")
            reset_seconds = 0.0
            if finished.any():
                before_reset = time.monotonic()
                env.reset(env_idx=np.flatnonzero(finished).tolist())
                observation = env.get_obs()
                reset_seconds = time.monotonic() - before_reset
            append_record(output_file, {
                "event": "decision", "world": world_id, "decision": decision,
                "time_monotonic": time.monotonic(), "env_seconds": time.monotonic() - start,
                "reset_seconds": reset_seconds, "executed_steps": executed,
                "completed": completed, "lane_infos": infos, "action_sha256": action_hash,
            })
        append_record(output_file, {"event": "finished", "time_monotonic": time.monotonic()})
    except BaseException as exc:
        stopped.set()
        requests.put((world_id, -1, None, exc))
        append_record(output_file, {"event": "error", "error": repr(exc),
                                    "traceback": traceback.format_exc()})
    finally:
        if env is not None:
            try:
                env.close(clear_cache=False)
            except BaseException as exc:
                stopped.set()
                requests.put((world_id, -1, None, exc))
                append_record(output_file, {"event": "error", "phase": "close", "error": repr(exc),
                                            "traceback": traceback.format_exc()})


def rank_main(args):
    import numpy as np
    import torch
    import yaml
    from types import SimpleNamespace

    runtime_root = Path(os.environ["MATRIX_RUNTIME_ROOT"])
    rlinf_root = Path(os.environ["MATRIX_RLINF_ROOT"])
    adapter = rlinf_root / "examples/embodiment/tools/robodojo_matrix_adapter"
    sys.path[:0] = [str(runtime_root), str(rlinf_root), str(adapter)]
    from sft80000_ext import build_policy

    rank = args.rank
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    os.environ["RANK"] = str(rank)
    os.environ["MOCK_OUTPUT"] = str(output)
    config = yaml.safe_load(Path(args.config).read_text())["env"]["train"]["task_config"]
    config["cuda_device"] = 0
    requests = queue.Queue()
    stopped = threading.Event()
    cold_capture_lock = threading.Lock()
    first_world_ready = threading.Event()
    threads = [threading.Thread(target=world_loop, args=(rank, world, args.start_time, config,
                                                          output, requests, stopped, cold_capture_lock,
                                                          args.world_init_mode, first_world_ready),
                                daemon=False)
               for world in range(2)]
    for thread in threads:
        thread.start()
    try:
        policy = build_policy(SimpleNamespace(model_path=os.environ["SFT80000_CHECKPOINT"]))
        append_record(output / f"policy-{rank}.jsonl", {
            "event": "ready", "time_monotonic": time.monotonic(),
            "pid": os.getpid(), "metadata": policy.model_metadata,
        })
        while any(thread.is_alive() for thread in threads):
            try:
                world_id, decision, obs, future = requests.get(timeout=1)
            except queue.Empty:
                continue
            if isinstance(future, BaseException):
                raise RuntimeError(f"world {world_id} failed") from future
            try:
                with torch.inference_mode():
                    action, _ = policy.predict_action_batch(obs)
                action = np.asarray(action.detach().cpu(), dtype=np.float32)
                if action.shape != (8, 50, 14):
                    raise ValueError(f"invalid action shape {action.shape}")
                append_record(output / f"policy-{rank}.jsonl", {
                    "event": "action", "world": world_id, "decision": decision,
                    "time_monotonic": time.monotonic(),
                    "action_sha256": hashlib.sha256(np.ascontiguousarray(action).tobytes()).hexdigest(),
                })
                future.set_result(action)
            except BaseException as exc:
                future.set_exception(exc)
                raise
        if stopped.is_set():
            raise RuntimeError("a world failed")
    finally:
        stopped.set()
        for thread in threads:
            thread.join(timeout=900)
        if any(thread.is_alive() for thread in threads):
            raise RuntimeError("world threads failed to terminate")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--start-time", type=float, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--world-init-mode", choices=WORLD_INIT_MODES, default="staggered_world")
    args = parser.parse_args()
    if not 0 <= args.rank < 8:
        raise ValueError("rank must be between 0 and 7")
    rank_main(args)


if __name__ == "__main__":
    main()
