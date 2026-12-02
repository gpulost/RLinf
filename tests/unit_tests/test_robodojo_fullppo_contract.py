import importlib.util
from pathlib import Path
from omegaconf import OmegaConf

FILE=Path(__file__).resolve().parents[2]/'examples/embodiment/tools/robodojo_fullppo/prepare.py'
spec=importlib.util.spec_from_file_location('fullppo_prepare',FILE)
prepare=importlib.util.module_from_spec(spec);spec.loader.exec_module(prepare)


def test_trial_retains_workload_and_normalization():
    cfg=OmegaConf.create({'actor':{'micro_batch_size':1,'global_batch_size':256,'model':{'refresh8':{'phase_trace_dir':'old','record_dir':'old'}}},'rollout':{'pipeline_stage_num':2,'model':{'num_action_chunks':50,'refresh8':{'phase_trace_dir':'old','record_dir':'old','text_sampling':'sample','cot_token_ppo':True}}},'runner':{'max_steps':-1,'logger':{'log_path':'old'}},'env':{'train':{'total_num_envs':64,'max_steps_per_rollout_epoch':2400,'task_config':{},'video_cfg':{}},'eval':{'task_config':{},'video_cfg':{}}}})
    cfg=prepare.configure(cfg,'/tmp/trial')
    assert cfg.actor.global_batch_size//(8*cfg.actor.micro_batch_size)==8
    assert cfg.env.train.total_num_envs//(8*cfg.rollout.pipeline_stage_num)==8
    assert cfg.env.train.max_steps_per_rollout_epoch//cfg.rollout.model.num_action_chunks==48
    assert cfg.rollout.model.refresh8.text_sampling=='sample' and cfg.rollout.model.refresh8.cot_token_ppo
    assert cfg.env.train.task_config.shared_world is True and cfg.runner.max_steps==1
