"""Derive a bounded one-stage/one-World PPO trial from resolved v18 YAML."""
from pathlib import Path
import argparse
import json
from omegaconf import OmegaConf, open_dict


def configure(cfg, output):
    output=Path(output)
    with open_dict(cfg):
        cfg.actor.micro_batch_size=4
        cfg.rollout.pipeline_stage_num=1
        cfg.runner.max_steps=1
        cfg.runner.logger.log_path=str(output/'logs')
        if 'per_worker_log_path' in cfg.runner: cfg.runner.per_worker_log_path=str(output/'worker-logs')
        for name in ('actor','rollout'):
            cfg[name].model.refresh8.phase_trace_dir=str(output/'phase-trace')
            cfg[name].model.refresh8.record_dir=str(output/'cot')
        for mode in ('train','eval'):
            cfg.env[mode].task_config.shared_world=True
            cfg.env[mode].video_cfg.video_base_dir=str(output/'video')
    if (cfg.env.train.total_num_envs, cfg.env.train.max_steps_per_rollout_epoch,
        cfg.rollout.model.num_action_chunks, cfg.actor.global_batch_size,
        cfg.actor.micro_batch_size,cfg.rollout.pipeline_stage_num)!=(64,2400,50,256,4,1):
        raise ValueError('v18 workload changed unexpectedly')
    if cfg.rollout.model.refresh8.text_sampling!='sample' or not cfg.rollout.model.refresh8.cot_token_ppo:
        raise ValueError('real sampled CoT PPO required')
    if '/candidate-shared-v18/' in OmegaConf.to_yaml(cfg,resolve=True):raise ValueError('v18 output remains')
    return cfg


def main():
    parser=argparse.ArgumentParser();parser.add_argument('v18',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    cfg=configure(OmegaConf.load(args.v18),args.output)
    (args.output/'config.yaml').write_text(OmegaConf.to_yaml(cfg))
    (args.output/'contract.json').write_text(json.dumps({'envs':64,'worlds_per_gpu':1,'lanes_per_world':8,'pipeline_stages':1,'chunks_per_lane':48,'controls_per_chunk':50,'global_batch_size':256,'microbatch_per_rank':4,'world_size':8,'gradient_accumulation':8,'max_outer_iterations':1,'behavior_policy':'real sampled DM05','baseline':'v18 except output paths, train stage/shared-world layout, microbatch and first-step bound'},indent=2)+'\n')

if __name__=='__main__': main()
