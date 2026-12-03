"""One 8-GPU RLinf rollout with the original checkpoint-80000 action contract."""
import json
import os
from pathlib import Path
import subprocess
import sys
import atexit
from datetime import datetime, timedelta, timezone
import time

import ray
from omegaconf import OmegaConf
from sft80000_ext import register
from matrix_contract import parse_gpu_map, validate_import_source, validate_topology
from sft80000_config import configure
from action_provenance import verify_action_transport
from actor_channel_sink import close_sink, run_cleanup, start_sink

register()
import rlinf
import robodojo_runtime
from rlinf.config import validate_cfg
from rlinf.scheduler import Cluster, Channel
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


def record_teardown(event, **details):
    path = Path(os.environ["MOCK_OUTPUT"]) / "teardown-events.jsonl"
    row = {"event": event, "pid": os.getpid(),
           "time_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(), **details}
    with path.open("a") as stream:
        stream.write(json.dumps(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run():
    output = Path(os.environ["MOCK_OUTPUT"])
    validate_import_source("rlinf", rlinf.__file__, os.environ["MATRIX_RLINF_ROOT"])
    validate_import_source("robodojo_runtime", robodojo_runtime.__file__, os.environ["MATRIX_RUNTIME_ROOT"])
    smoke = os.environ.get("SFT80000_SMOKE") == "1"
    smoke_lanes = int(os.environ.get("SFT80000_SMOKE_LANES", "2"))
    smoke_decisions = int(os.environ.get("SFT80000_SMOKE_DECISIONS", "2"))
    smoke_worlds = int(os.environ.get("SFT80000_SMOKE_WORLDS", "1"))
    lanes_per_world = int(os.environ.get("SFT80000_LANES_PER_WORLD", "16"))
    reset_value = os.environ.get("SFT80000_RESET_CONCURRENCY")
    reset_concurrency = int(reset_value) if reset_value else None
    task_name = os.environ.get("SFT80000_TASK", "put_bottles_into_dustbin")
    layout_seed = int(os.environ["SFT80000_LAYOUT_RNG_SEED"]) if task_name == "general_pickup" else None
    if task_name == "general_pickup":
        if "SFT80000_POLICY_SEED" not in os.environ:
            raise ValueError("general_pickup requires SFT80000_POLICY_SEED")
        from general_pickup_workload import describe_workload
        describe_workload(os.environ["ROBODOJO_ASSETS_ROOT"], layout_seed=layout_seed,
                          policy_seed=int(os.environ["SFT80000_POLICY_SEED"]),
                          output=output / "workload.json")
    cfg = OmegaConf.load(os.environ["MATRIX_CONFIG_PATH"])
    cfg = validate_cfg(configure(cfg, os.environ["SFT80000_CHECKPOINT"], output, os.environ["ROBODOJO_ASSETS_ROOT"], smoke=smoke, lanes_per_world=lanes_per_world, reset_concurrency=reset_concurrency, task_name=task_name, layout_rng_seed=layout_seed, smoke_lanes=smoke_lanes, smoke_decisions=smoke_decisions, smoke_worlds=smoke_worlds))
    (output / "resolved-config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    cluster = Cluster(cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path)
    placement = HybridComponentPlacement(cfg, cluster)
    rollout = MultiStepRolloutWorker.create_group(cfg).launch(cluster, name=cfg.rollout.group_name,
                                                              placement_strategy=placement.get_strategy("rollout"))
    env = EnvWorker.create_group(cfg).launch(cluster, name=cfg.env.group_name,
                                            placement_strategy=placement.get_strategy("env"))
    actor_chan, env_chan, roll_chan = (Channel.create(name) for name in ("SftSink", "Env", "Rollout"))
    counts, errors = {}, []
    sink = start_sink(actor_chan, counts, errors)
    started = time.monotonic()
    guard = None
    gpu_guard_requested = "SFT80000_MAX_GPU_USED_RATIO" in os.environ
    try:
        stagger = os.environ.get("SFT80000_STAGGER_INIT") == "1"
        guard = None
        if stagger:
            if smoke or task_name != "general_pickup":
                raise ValueError("staggered initialization is for the full general_pickup workload")
            from staggered_init import CgroupGuard, run_staggered_init
            guard = CgroupGuard(output / "cgroup-admission.jsonl",
                                limit_ratio=float(os.environ.get("SFT80000_CGROUP_MAX_RATIO", "0.95")))
            if gpu_guard_requested:
                from gpu_memory_guard import CombinedGuard, GpuMemoryGuard
                gpu_guard = GpuMemoryGuard(output / "gpu-admission.jsonl",
                    limit_ratio=float(os.environ["SFT80000_MAX_GPU_USED_RATIO"]))
                guard = CombinedGuard(guard, gpu_guard)
            guard.sample("before-model-load")
            rollout.init_worker().wait()
            guard.sample("after-model-load")
            handle = env.init_worker()
            run_staggered_init(output, handle, 8, guard,
                               rank_timeout_s=int(os.environ.get("SFT80000_RANK_INIT_TIMEOUT_S", "3600")))
        else:
            a, b = rollout.init_worker(), env.init_worker()
            a.wait(); b.wait()
        residents = rollout.sft_resident().wait()
        topology = env.sft_topology().wait()
        if smoke:
            if (len(topology) != 1 or topology[0]["rank"] != 0 or topology[0]["stage_count"] != 1
                    or len(topology[0]["stages"]) != 1 or len(topology[0]["stages"][0]) != smoke_worlds
                    or any(world["lanes"] != smoke_lanes for world in topology[0]["stages"][0])
                    or len({world["pid"] for world in topology[0]["stages"][0]}) != smoke_worlds):
                raise RuntimeError(f"wrong smoke topology: {topology}")
        else:
            validate_topology(topology, 2, lanes_per_world)
        if task_name == "general_pickup":
            from general_pickup_workload import validate_native_worlds
            validate_native_worlds(topology)
        required_camera_reads = os.environ.get("SFT80000_REQUIRE_CAMERA_EXTRA_READS")
        if required_camera_reads is not None:
            from matrix_contract import validate_camera_settings
            validate_camera_settings(topology, int(required_camera_reads),
                prestart=os.environ.get("SFT80000_REQUIRE_PRESTART") == "1")
        if os.environ.get("SFT80000_REQUIRE_CANDIDATE_STATE_ONLY") == "1":
            from matrix_contract import validate_stateonly_candidate
            validate_stateonly_candidate(
                topology, malloc_arena_max=os.environ.get("SFT80000_MALLOC_ARENA_MAX"))
        required_geometry = os.environ.get("SFT80000_REQUIRE_POOLED_GEOMETRY")
        if required_geometry:
            from matrix_contract import validate_pooled_geometry
            validate_pooled_geometry(topology, required_geometry)
        if os.environ.get("SFT80000_REQUIRE_NATIVE_POOL_AUDIT") == "1":
            from matrix_contract import validate_native_instance_pool
            validate_native_instance_pool(topology, smoke_lanes if smoke else lanes_per_world)
        if os.environ.get("SFT80000_REQUIRE_GRIPPER_SNAPSHOT") == "1":
            from matrix_contract import validate_gripper_snapshot
            validate_gripper_snapshot(topology)
        (output / "topology.json").write_text(json.dumps(topology, indent=2))
        ready = time.monotonic()
        env.set_global_step(0).wait(); rollout.set_global_step(0).wait()
        step_start = time.monotonic()
        e = env.interact(input_channel=env_chan, rollout_channel=roll_chan, reward_channel=None)
        r = rollout.generate(input_channel=roll_chan, output_channel=env_chan, actor_channel=actor_chan)
        if guard is not None:
            while not (e.done() and r.done()):
                try:
                    guard.sample("rollout")
                except MemoryError:
                    (output / "init-gates" / "abort").write_text("memory pressure\n")
                    raise
                time.sleep(2)
        e.wait(); r.wait()
        elapsed = time.monotonic() - step_start
        after = rollout.sft_resident().wait()
        if env.sft_topology().wait() != topology:
            raise RuntimeError("runtime topology changed during rollout")
        gpu_output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                               "--format=csv,noheader,nounits"], text=True)
        gpu_by_pid = parse_gpu_map(gpu_output)
        starts = {item["rank"]: item for item in residents}
        rank_gpu = {}
        for item in after:
            before = starts[item["rank"]]
            params = item["parameter_bytes_by_device"]
            if item["stage_count"] != 1 or item["pid"] != before["pid"] or params != before["parameter_bytes_by_device"]:
                raise RuntimeError("policy residency or stage changed")
            if not params or any(not key.startswith("cuda") for key in params) or sum(params.values()) <= 0:
                raise RuntimeError(f"policy weights are not CUDA resident: {params}")
            uuids = gpu_by_pid.get(item["pid"], set())
            if len(uuids) != 1:
                raise RuntimeError("policy process does not occupy exactly one GPU")
            rank_gpu[item["rank"]] = next(iter(uuids))
        expected_ranks = 1 if smoke else 8
        if set(rank_gpu) != set(range(expected_ranks)) or len(set(rank_gpu.values())) != expected_ranks:
            raise RuntimeError("expected one real model per GPU")
        for rank in topology:
            for world in rank["stages"][0]:
                if gpu_by_pid.get(world["pid"], set()) != {rank_gpu[rank["rank"]]}:
                    raise RuntimeError("world and policy are on different GPUs")
        (output / "residency.json").write_text(json.dumps({"start": residents, "end": after}, indent=2))
        rows = [json.loads(line) for path in output.glob("chunk-*.jsonl") for line in path.read_text().splitlines()]
        policy_rows = [json.loads(line) for path in output.glob("sft-policy-*.jsonl") for line in path.read_text().splitlines()]
        batches, lanes = (smoke_decisions, smoke_lanes * smoke_worlds) if smoke else (384, 2 * lanes_per_world)
        if len(rows) != batches or any(row["requested_lanes"] != lanes or row["horizon"] != 50 for row in rows):
            raise RuntimeError("rollout did not complete the configured policy batches")
        proof = verify_action_transport(policy_rows, rows, expected_lanes=batches * lanes, expected_batches=batches)
        policy_files = list(output.glob("sft-policy-*.jsonl"))
        chunk_files = list(output.glob("chunk-*.jsonl"))
        if len(policy_files) != expected_ranks or len(chunk_files) != expected_ranks or any(
            len(path.read_text().splitlines()) != (smoke_decisions if smoke else 48) for path in policy_files + chunk_files
        ):
            raise RuntimeError("expected 48 action batches on each policy and environment rank")
        graph_by_process = {}
        if os.environ.get("SFT80000_VELOCITY_GRAPH") == "1":
            for path in policy_files:
                final = json.loads(path.read_text().splitlines()[-1]).get("graph_stats")
                if not isinstance(final, dict) or final.get("replays", 0) <= 0:
                    raise RuntimeError(f"requested graph did not replay: {path}")
                if os.environ.get("SFT80000_STRICT_GRAPH") == "1" and final.get("fallbacks") != 0:
                    raise RuntimeError(f"requested strict graph had fallback: {path}")
                graph_by_process[path.stem.removeprefix("sft-policy-")] = final
        completed = [lane for row in rows for lane in row["lanes"] if lane["terminated"] or lane["truncated"]]
        summary = {"initialization_seconds_including_env_reset": ready - started,
                   "rollout_seconds": elapsed, "policy_decisions": len(rows) * lanes,
                   "maximum_action_slots": len(rows) * lanes * 50,
                   "executed_steps": sum(row["executed"] for row in rows),
                   "completed_episodes": len(completed),
                   "successful_episodes": sum(bool(x["success_once"]) for x in completed),
                   "task_name": task_name, "layout_rng_seed": layout_seed,
                   "policy_seed_base": int(os.environ["SFT80000_POLICY_SEED"]) if "SFT80000_POLICY_SEED" in os.environ else None,
                   "worlds_per_gpu": smoke_worlds if smoke else 2,
                   "lanes_per_world": smoke_lanes if smoke else lanes_per_world,
                   "nominal_inference_batch_size": int(os.environ.get("SFT80000_BATCH_SIZE", "4")),
                   "velocity_graph_enabled": os.environ.get("SFT80000_VELOCITY_GRAPH") == "1",
                   "action_transport": proof, "graph_by_process": graph_by_process,
                   "sink_counts": counts, "sink_errors": errors}
        (output / "result.json").write_text(json.dumps(summary, indent=2))
    except BaseException:
        if gpu_guard_requested:
            (output / "init-gates").mkdir(exist_ok=True)
            (output / "init-gates" / "abort").write_text("guarded execution failed\n")
        raise
    finally:
        primary = sys.exc_info()[1]

        def close_environments():
            if not ray.is_initialized():
                # RLinf's failed-worker signal handler already killed the actors and stopped Ray.
                # Submitting to an old actor would implicitly start a different Ray session.
                record_teardown("environment_close_unavailable", reason="ray_already_stopped")
                if primary is None:
                    raise RuntimeError("Ray stopped before environment close")
                return
            if guard is not None and (output / "init-gates" / "abort").exists():
                for group in (env, rollout):
                    for item in group.worker_info_list:
                        ray.kill(item.worker, no_restart=True)
            else:
                record_teardown("sft_close_start")
                closed = env.sft_close().wait()
                record_teardown("sft_close_return", closed=closed)
                if not closed or not all(value is True for value in closed):
                    raise RuntimeError(f"environment close did not succeed: {closed}")

        def close_channel():
            record_teardown("sink_close_start")
            close_sink(actor_chan if ray.is_initialized() else None, sink, errors)
            record_teardown("sink_joined", counts=counts)

        def stop_ray():
            record_teardown("ray_shutdown_start")
            ray.shutdown()
            record_teardown("ray_shutdown_return")

        run_cleanup([("environment", close_environments), ("sink", close_channel),
                     ("ray", stop_ray)], primary, record_teardown)


if __name__ == "__main__":
    atexit.register(record_teardown, "driver_atexit")
    run()
    record_teardown("driver_return")
