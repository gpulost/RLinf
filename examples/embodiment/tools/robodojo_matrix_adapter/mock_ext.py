import os,time,json,datetime,torch
from pathlib import Path

def mock_predict(self,env_obs,**kwargs):
 b=len(env_obs['states']);h=50;a=14
 return torch.zeros((b,h,a),dtype=torch.float32),{'prev_logprobs':torch.zeros((b,h,a)),'prev_values':torch.zeros((b,2561)),'forward_inputs':{'mock':torch.zeros((b,1))}}
def mock_value(self,env_obs,**kwargs):return torch.zeros((len(env_obs['states']),2561))

def register():
 from ablation_ext import register as original
 original()
 from rlinf.models import register_model
 from ablation_ext import get_model as actual_builder
 import types
 def builder(cfg,torch_dtype=None):
  policy=actual_builder(cfg,torch_dtype=torch_dtype)
  policy.predict_action_batch=types.MethodType(mock_predict,policy)
  policy.predict_value_batch=types.MethodType(mock_value,policy)
  return policy
 register_model('dm05_pi05',builder,category='embodied',force=True)
 from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
 if not getattr(MultiStepRolloutWorker,'_mock_resident_installed',False):
  orig_init=MultiStepRolloutWorker.init_worker
  def resident_init(self):
   orig_init(self)
   if self.enable_offload:self.reload_model();self.enable_offload=False
   details={};n=0
   for name,p in self.hf_model.named_parameters():
    key=str(p.device);n+=p.numel();details[key]=details.get(key,0)+p.numel()*p.element_size()
   buffers={}
   for name,b in self.hf_model.named_buffers():
    key=str(b.device);buffers[key]=buffers.get(key,0)+b.numel()*b.element_size()
   assert len(details)==1 and next(iter(details)).startswith('cuda'),details
   print('MOCK_RESIDENT',os.getpid(),'rank',self._rank,'parameter_count',n,'parameter_bytes_by_device',details,'buffer_bytes_by_device',buffers,'cuda_allocated',torch.cuda.memory_allocated(),'cuda_reserved',torch.cuda.memory_reserved(),flush=True)
  def matrix_resident(self):
   params={};buffers={}
   for name,p in self.hf_model.named_parameters():params[str(p.device)]=params.get(str(p.device),0)+p.numel()*p.element_size()
   for name,b in self.hf_model.named_buffers():buffers[str(b.device)]=buffers.get(str(b.device),0)+b.numel()*b.element_size()
   return {'rank':self._rank,'stage_count':self.num_pipeline_stages,'pid':os.getpid(),'cuda_parameter_bytes':sum(v for k,v in params.items() if k.startswith('cuda')),'non_cuda_parameter_bytes':sum(v for k,v in params.items() if not k.startswith('cuda')),'parameter_bytes_by_device':params,'buffer_bytes_by_device':buffers,'cuda_allocated':torch.cuda.memory_allocated(),'cuda_reserved':torch.cuda.memory_reserved()}
  MultiStepRolloutWorker.matrix_resident=matrix_resident
  MultiStepRolloutWorker.init_worker=resident_init;MultiStepRolloutWorker._mock_resident_installed=True
 from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv
 if getattr(RoboDojoEnv,'_mock_metrics_installed',False):return
 orig=RoboDojoEnv.chunk_step
 def timed(self,actions):
  t=time.monotonic();result=orig(self,actions);dt=time.monotonic()-t
  _,_,terminated,truncated,infos=result;info=infos[-1];mask=info.get('executed_mask')
  record={'time':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'pid':os.getpid(),'instance':id(self),'requested_lanes':int(actions.shape[0]),'horizon':int(actions.shape[1]),'executed':int(mask.sum().item()) if mask is not None else None,'terminated':int(terminated.any(dim=1).sum().item()),'truncated':int(truncated.any(dim=1).sum().item()),'seconds':dt}
  with (Path(os.environ['MOCK_OUTPUT'])/f'chunk-{os.getpid()}.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  return result
 RoboDojoEnv.chunk_step=timed;RoboDojoEnv._mock_metrics_installed=True
 from rlinf.workers.env.env_worker import EnvWorker,get_env_attr
 def close_mock(self):
  for env in self.env_list:
   closer=get_env_attr(env,'close')
   if closer is not None:closer()
  return True
 def matrix_topology(self):
  import ray
  stages=[]
  for env in self.env_list:
   process=get_env_attr(env,'_process')
   if process is None:raise RuntimeError('missing RoboDojoProcess for stage')
   stages.append(ray.get(process.world_topology.remote()))
  return {'rank':self._rank,'stage_count':len(self.env_list),'stages':stages}
 EnvWorker.matrix_topology=matrix_topology
 EnvWorker.close_mock=close_mock
