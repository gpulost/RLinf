"""Configure the checkpoint-80000 rollout contract without loading a model."""
from pathlib import Path
from omegaconf import open_dict
from matrix_contract import configure_assets_root, configure_workload
from output_isolation import isolate_outputs

def configure(cfg, checkpoint, output, assets, *, smoke=False, lanes_per_world=16, reset_concurrency=None):
    output = Path(output)
    with open_dict(cfg):
        configure_assets_root(cfg, assets)
        if smoke:
            cfg.rollout.pipeline_stage_num = 1
            cfg.env.train.task_config.shared_world = True
            cfg.env.train.task_config.shared_world_lanes_per_world = 2
            cfg.env.train.total_num_envs = 2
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
        train.task_config.random = True
        train.seeds_path = None
        train.use_fixed_reset_state_ids = False
        train.max_steps_per_rollout_epoch = 100 if smoke else 2400
        train.rollout_epoch = 1
        if train.max_episode_steps != 700 or train.task_config.max_episode_steps != 700:
            raise ValueError("expected 700-step native and RLinf episode limits")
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
