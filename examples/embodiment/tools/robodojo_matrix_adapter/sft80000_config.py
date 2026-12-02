"""Configure the checkpoint-80000 rollout contract without loading a model."""
from pathlib import Path
import os
from omegaconf import open_dict
from matrix_contract import configure_assets_root, configure_workload
from output_isolation import isolate_outputs

def configure(cfg, checkpoint, output, assets, *, smoke=False, lanes_per_world=16, reset_concurrency=None, task_name="put_bottles_into_dustbin", layout_rng_seed=None, smoke_lanes=2, smoke_decisions=2, smoke_worlds=1, allow_full_probe=False, multinode=False):
    output = Path(output)
    with open_dict(cfg):
        configure_assets_root(cfg, assets)
        if multinode:
            if smoke or lanes_per_world != 16 or task_name != "general_pickup":
                raise ValueError("multi-node mode requires full general_pickup, 16 lanes and no smoke")
            from multinode_support import node_count
            cfg.cluster.num_nodes = node_count()
        if smoke:
            maximum = 48 if allow_full_probe else 6
            if smoke_worlds not in (1, 2) or smoke_lanes not in (2, 4, 8, 16) or smoke_decisions not in range(1, maximum + 1):
                raise ValueError(f"probe requires 1–2 worlds, 2/4/8/16 lanes and 1–{maximum} decisions")
            cfg.rollout.pipeline_stage_num = 1
            cfg.env.train.task_config.shared_world = True
            cfg.env.train.task_config.shared_world_lanes_per_world = smoke_lanes
            cfg.env.train.total_num_envs = smoke_lanes * smoke_worlds
            if reset_concurrency is not None:
                if reset_concurrency < 1:
                    raise ValueError("reset concurrency must be positive")
                cfg.env.train.task_config.shared_world_reset_concurrency = reset_concurrency
            cfg.cluster.component_placement.actor = "0"
            cfg.cluster.component_placement["env,rollout"] = "0"
        else:
            if lanes_per_world not in (8, 16):
                raise ValueError("production lanes per world must be 8 or 16")
            configure_workload(cfg, 2, lanes_per_world, reset_concurrency)
        isolate_outputs(cfg, output)
        train = cfg.env.train
        train.state_action_order = "native"
        train.pop("w1_gripper_width_m", None)
        train.auto_reset = True
        train.ignore_terminations = False
        train.center_crop = False
        train.task_config.save_dir = str(output / "logs")
        if task_name not in ("put_bottles_into_dustbin", "general_pickup"):
            raise ValueError("unsupported rollout task")
        train.task_config.task_name = task_name
        train.task_config.random = True
        cache_dir = os.environ.get("SFT80000_UJITSO_CACHE_DIR")
        if cache_dir is not None:
            from ujitso_cache import add_cache_args
            train.task_config.kit_args = add_cache_args(train.task_config.get("kit_args", ""), cache_dir)
        if task_name == "general_pickup":
            if train.task_config.get("env_cfg_type") not in (None, "arx_x5"):
                raise ValueError("general_pickup rollout requires arx_x5")
            if type(layout_rng_seed) is not int or layout_rng_seed < 0:
                raise ValueError("general_pickup requires a nonnegative layout RNG seed")
            train.task_config.layout_rng_seed = layout_rng_seed
            train.max_episode_steps = 200
            train.task_config.max_episode_steps = 200
        train.seeds_path = None
        train.use_fixed_reset_state_ids = False
        train.max_steps_per_rollout_epoch = smoke_decisions * 50 if smoke else 2400
        train.rollout_epoch = 1
        expected_horizon = 200 if task_name == "general_pickup" else 700
        if train.max_episode_steps != expected_horizon or train.task_config.max_episode_steps != expected_horizon:
            raise ValueError(f"expected {expected_horizon}-step native and RLinf episode limits")
        for model in (cfg.actor.model, cfg.rollout.model):
            model.model_type = "dm05_robodojo_sft"
            model.model_path = checkpoint
            model.num_action_chunks = 50
            model.is_lora = False
        cfg.rollout.collect_prev_infos = False
        cfg.rollout.collect_final_values = False
        cfg.rollout.collect_transitions = False
        cfg.rollout.enable_offload = False
        cfg.rollout.enable_cuda_graph = False  # Model-owned optimization is independent.
        cfg.rollout.enable_torch_compile = False
        cfg.runner.ckpt_path = None
    return cfg
