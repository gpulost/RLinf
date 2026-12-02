"""Add lightweight measurements to the existing v18 extension, no policy replacement."""
import functools
import json
import os
from pathlib import Path
import time


def _log(name, data):
    root=Path(os.environ['FULLPPO_OUTPUT'])/'telemetry';root.mkdir(parents=True,exist_ok=True)
    row={'pid':os.getpid(),'rank':os.environ.get('RANK'),'group':os.environ.get('GROUP_NAME'),**data}
    with (root/f'{name}-{os.getpid()}.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')


def register():
    from ablation_ext import register as original
    original()
    from dexbotic.rl.pi05 import batched
    if not getattr(batched.sample_text_batch,'_fullppo_observed',False):
        fn=batched.sample_text_batch
        @functools.wraps(fn)
        def observed(model,tokenizer,prompts,masks,cfg,**kwargs):
            started=time.monotonic()
            try:return fn(model,tokenizer,prompts,masks,cfg,**kwargs)
            finally:_log('inference-batch',{'batch':len(prompts),'elapsed_host_seconds':time.monotonic()-started,'mode':kwargs.get('mode','train')})
        observed._fullppo_observed=True
        batched.sample_text_batch=observed
    from rlinf.workers.env.env_worker import EnvWorker
    if not getattr(EnvWorker.init_worker,'_fullppo_observed',False):
        init=EnvWorker.init_worker
        @functools.wraps(init)
        def env_init(self,*args,**kwargs):
            result=init(self,*args,**kwargs)
            if self.stage_num!=1 or self.train_num_envs_per_stage!=8 or self.n_train_chunk_steps!=48:
                raise RuntimeError('unexpected rollout stage or env routing')
            _log('env-routing',{'stages':self.stage_num,'envs_per_stage':self.train_num_envs_per_stage,'action_chunks':self.n_train_chunk_steps,'initialized_envs':len(self.env_list)})
            return result
        env_init._fullppo_observed=True;EnvWorker.init_worker=env_init
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    if not getattr(EmbodiedFSDPActor.init_worker,'_fullppo_observed',False):
        init_actor=EmbodiedFSDPActor.init_worker
        @functools.wraps(init_actor)
        def actor_init(self,*args,**kwargs):
            result=init_actor(self,*args,**kwargs)
            if self.gradient_accumulation!=8:raise RuntimeError('unexpected PPO gradient accumulation')
            _log('actor-routing',{'global_batch':self.cfg.actor.global_batch_size,'microbatch':self.cfg.actor.micro_batch_size,'world_size':self._world_size,'gradient_accumulation':self.gradient_accumulation})
            return result
        actor_init._fullppo_observed=True;EmbodiedFSDPActor.init_worker=actor_init
