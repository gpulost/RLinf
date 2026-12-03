"""Validate the live one-stage/multiworld topology, not just its configuration."""
SCHEMA = 'one-stage-multiworld-v1'


def configure_assets_root(cfg, assets_root):
    """Apply an explicit assets override to the worker configs."""
    if assets_root:
        cfg.env.train.assets_path = assets_root
        cfg.env.eval.assets_path = assets_root


def configure_inference_pair(cfg, arm, seeds_path):
    """Use identical fixed resets only when an inference comparison is requested."""
    if arm is None:
        return
    if arm not in ("real", "mock", "graph"):
        raise ValueError("PAIR_ARM must be real, mock or graph")
    if not seeds_path:
        raise ValueError("PAIR_SEEDS_PATH is required for paired inference")
    if arm == "graph":
        sampling = cfg.rollout.model.refresh8
        if sampling.native_decode_cuda_graph or not sampling.cot_token_ppo or sampling.text_sampling != "sample":
            raise ValueError("Graph arm requires sampled CoT PPO with the refresh8 Graph disabled")
        cfg.rollout.model.inference_optimizations = {
            "enabled": True,
            "native_decode_graph": True,
            "delimiter_ids_cache": True,
            "blocked_index_reuse": True,
        }
    cfg.env.train.task_config.random = False
    cfg.env.train.seeds_path = seeds_path
    cfg.env.train.use_fixed_reset_state_ids = True
    for model in (cfg.actor.model, cfg.rollout.model):
        model.refresh8.record_dir = ""
        model.refresh8.phase_trace_dir = ""


def configure_closed_loop(cfg):
    """The real rollout uses sampled CoT and both proven Graph optimizations."""
    cfg.env.train.task_config.random = True
    cfg.env.train.seeds_path = None
    cfg.env.train.use_fixed_reset_state_ids = False
    if (cfg.env.train.max_steps_per_rollout_epoch != 2400
            or cfg.env.train.rollout_epoch != 1
            or cfg.actor.model.num_action_chunks != 50):
        raise ValueError("unexpected rollout schedule")
    refresh = cfg.rollout.model.refresh8
    if refresh.native_decode_cuda_graph or not refresh.cot_token_ppo or refresh.text_sampling != "sample":
        raise ValueError("closed-loop rollout requires sampled CoT with legacy Graph disabled")
    cfg.rollout.model.inference_optimizations = {
        "enabled": True, "native_decode_graph": True,
        "ae_velocity_graph": True, "ae_prefix_stage_once": True,
        "delimiter_ids_cache": True, "blocked_index_reuse": True,
    }
    # The worker merges the struct-locked actor model and rollout model.
    # Declare the same keys with safe defaults in the actor template.
    cfg.actor.model.inference_optimizations = {
        key: False for key in cfg.rollout.model.inference_optimizations
    }


def configure_state_action_order(cfg, order):
    """Select the adapter layout expected by the policy for this run."""
    if order is None:
        return
    if order not in ("native", "aloha"):
        raise ValueError("MATRIX_STATE_ACTION_ORDER must be native or aloha")
    cfg.env.train.state_action_order = order


def configure_w1_gripper_width(cfg, width):
    """Optionally map a W1 gripper width to the simulator's unit interval."""
    if width is None:
        return
    cfg.env.train.w1_gripper_width_m = float(width)


def validate_topology(ranks, worlds, lanes):
    if len(ranks) != 8 or {r['rank'] for r in ranks} != set(range(8)):
        raise ValueError('expected exactly eight distinct environment ranks')
    pids = []
    for rank in ranks:
        if rank['stage_count'] != 1 or len(rank['stages']) != 1:
            raise ValueError(f"rank {rank['rank']}: expected exactly one stage")
        stage = rank['stages'][0]
        if len(stage) != worlds:
            raise ValueError(f"rank {rank['rank']}: wrong actual world count")
        for world in stage:
            if type(world['pid']) is not int or world['pid'] <= 0 or world['lanes'] != lanes:
                raise ValueError(f"rank {rank['rank']}: invalid world identity or lane count")
            pids.append(world['pid'])
    if len(set(pids)) != len(pids):
        raise ValueError('world process identities must be unique across ranks')


def validate_camera_settings(ranks, extra_reads):
    """Audit the settings reported by every actual Isaac World process."""
    if type(extra_reads) is not int or not 0 <= extra_reads <= 8:
        raise ValueError('invalid required camera extra reads')
    for rank in ranks:
        for stage in rank['stages']:
            for world in stage:
                if world.get('capture_extra_reads') != extra_reads or world.get('prestart_candidate') is not False:
                    raise ValueError(f"rank {rank['rank']}: unexpected World settings: {world}")


def validate_stateonly_candidate(ranks):
    """Check the World-reported candidate mode and default allocator."""
    for rank in ranks:
        for stage in rank['stages']:
            for world in stage:
                if world.get('candidate_state_only') is not True or world.get('malloc_arena_max', '') is not None:
                    raise ValueError(f"rank {rank['rank']}: unexpected candidate or allocator: {world}")


def validate_direct_reset_capture(ranks):
    """Validate direct reset and synchronized, single-read Kit settings in every World."""
    required = {
        "reset_mode": "reset_dr_fast",
        "candidate_processes": 0,
        "prestart_candidate": False,
        "capture_mode": "zero_delay",
        "capture_extra_reads": 0,
        "hydra_wait_idle": 1,
        "hydra_render_complete_order": 1000,
    }
    for rank in ranks:
        for stage in rank["stages"]:
            for world in stage:
                for field, expected in required.items():
                    if world.get(field) != expected:
                        raise ValueError(
                            f"rank {rank['rank']} World {world.get('pid')}: "
                            f"{field}={world.get(field)!r}, expected {expected!r}"
                        )


def configure_workload(cfg, worlds, lanes, reset_concurrency=None):
    if worlds not in (1, 2, 4) or lanes not in (4, 8, 16):
        raise ValueError('unsupported matrix dimensions')
    cfg.env.train.task_config.shared_world = True
    cfg.rollout.pipeline_stage_num = 1
    cfg.env.train.task_config.shared_world_lanes_per_world = lanes
    cfg.env.train.total_num_envs = 8 * worlds * lanes
    if reset_concurrency is not None:
        if type(reset_concurrency) is not int or reset_concurrency < 1:
            raise ValueError('reset concurrency must be a positive integer')
        cfg.env.train.task_config.shared_world_reset_concurrency = reset_concurrency


def validate_import_source(name, source, root):
    from pathlib import Path
    if not source:
        raise RuntimeError(f'{name} has no import file')
    source, root = Path(source).resolve(), Path(root).resolve()
    if not source.is_relative_to(root):
        raise RuntimeError(f'{name} import {source} is outside {root}')


def parse_gpu_map(data):
    import csv
    import io
    result = {}
    for row in csv.reader(io.StringIO(data)):
        if not row or all(not x.strip() for x in row):
            continue
        if len(row) != 2 or not row[0].strip().isdigit() or not row[1].strip():
            raise ValueError(f'invalid GPU process row: {row!r}')
        result.setdefault(int(row[0].strip()), set()).add(row[1].strip())
    if any(len(uuids) != 1 for uuids in result.values()):
        raise ValueError('a process appears on multiple GPUs')
    return result
