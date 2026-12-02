import os,time,json,datetime,torch,hashlib,numpy as np,sys
from pathlib import Path

def _input_hash(env_obs):
 h=hashlib.sha256()
 for key in ('main_images','wrist_images','states','task_descriptions'):
  h.update(key.encode()+b'\0');value=env_obs.get(key)
  if value is None:h.update(b'none');continue
  if key=='task_descriptions':h.update(json.dumps(list(value),ensure_ascii=False,separators=(',',':')).encode());continue
  if torch.is_tensor(value):value=value.detach().cpu().numpy()
  a=np.ascontiguousarray(value);h.update(str(a.dtype).encode()+str(a.shape).encode());h.update(a.tobytes())
 return h.hexdigest()

def _run_and_discard(policy, method, env_obs, original, kwargs):
    batch = len(env_obs["states"])
    arm = os.environ.get("PAIR_ARM")
    if arm is not None:
        closed_loop = os.environ.get("CLOSED_LOOP_POLICY") == "1"
        digest = None if closed_loop else _input_hash(env_obs)
        stats = None
        if arm == "graph":
            stats = getattr(policy.dm05, "native_decode_graph_stats", None)
            if not callable(stats):
                raise RuntimeError("sampled model Graph stats unavailable")
        if not closed_loop:
            torch.cuda.synchronize()
        start = time.monotonic()
        before = stats() if stats else None
        def ae_stats():
            graph = getattr(policy.dm05, "_ae_velocity_graphs", None)
            return graph.stats() if graph is not None else None
        ae_before = ae_stats() if closed_loop else None
        result = None
        if arm in ("real", "graph"):
            result = original(env_obs=env_obs, **kwargs)
        if not closed_loop:
            torch.cuda.synchronize()
        if closed_loop and arm != "graph":
            raise RuntimeError("closed-loop requires the sampled Graph arm")
        action_data = None
        action_batch = None
        if closed_loop and method == "action":
            from action_provenance import action_fingerprints, batch_fingerprint
            action_data = action_fingerprints(result[0])
            action_batch = batch_fingerprint(result[0])
        record = {
            "actions": action_data, "action_batch_sha256": action_batch, "method": method, "batch": batch, "input_hash": digest,
            "seconds": time.monotonic() - start, "graph_before": before,
            "graph_after": stats() if stats else None,
            "ae_graph_before": ae_before, "ae_graph_after": ae_stats() if closed_loop else None,
        }
        path = Path(os.environ["MOCK_OUTPUT"]) / f"pair-policy-{os.getpid()}.jsonl"
        with path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        if closed_loop:
            return result
    values = torch.zeros((batch, 2561))
    if method == "value":
        return values
    actions = torch.zeros((batch, 50, 14), dtype=torch.float32)
    return actions, {
        "prev_logprobs": torch.zeros_like(actions), "prev_values": values,
        "forward_inputs": {"mock": torch.zeros((batch, 1))},
    }

def register():
 if os.environ.get('PAIR_ARM')=='graph' and os.environ.get('GROUP_NAME')=='RolloutGroup':
  root=Path(os.environ['GRAPH_DEXBOTIC_ROOT']).resolve()
  if any(x=='dexbotic' or x.startswith('dexbotic.') for x in sys.modules):raise RuntimeError('dexbotic already imported before rollout model source selection')
  sys.path.insert(0,str(root))
  import importlib
  actual=importlib.import_module('dexbotic.rl.pi05.register').__file__
  if not Path(actual).resolve().is_relative_to(root):raise RuntimeError('wrong rollout dexbotic source')
  with (Path(os.environ['MOCK_OUTPUT'])/f'graph-import-{os.getpid()}.json').open('w') as stream:json.dump({'group':os.environ['GROUP_NAME'],'dexbotic_register':actual},stream)
 from ablation_ext import register as original
 original()
 from rlinf.models import register_model
 from ablation_ext import get_model as actual_builder
 import types
 def builder(cfg,torch_dtype=None):
  policy=actual_builder(cfg,torch_dtype=torch_dtype)
  if os.environ.get('PAIR_ARM') is not None:
   from pair_provenance import write_for_policy
   write_for_policy(policy,cfg)
  action=policy.predict_action_batch;value=policy.predict_value_batch
  def predict(self,env_obs,**kwargs):return _run_and_discard(self,'action',env_obs,action,kwargs)
  def bootstrap(self,env_obs,**kwargs):return _run_and_discard(self,'value',env_obs,value,kwargs)
  policy.predict_action_batch=types.MethodType(predict,policy)
  policy.predict_value_batch=types.MethodType(bootstrap,policy)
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
   return {'rank':self._rank,'stage_count':self.num_pipeline_stages,'pid':os.getpid(),'cuda_launch_blocking':os.environ.get('CUDA_LAUNCH_BLOCKING'),'cuda_parameter_bytes':sum(v for k,v in params.items() if k.startswith('cuda')),'non_cuda_parameter_bytes':sum(v for k,v in params.items() if not k.startswith('cuda')),'parameter_bytes_by_device':params,'buffer_bytes_by_device':buffers,'cuda_allocated':torch.cuda.memory_allocated(),'cuda_reserved':torch.cuda.memory_reserved()}
  MultiStepRolloutWorker.matrix_resident=matrix_resident
  MultiStepRolloutWorker.init_worker=resident_init;MultiStepRolloutWorker._mock_resident_installed=True
 from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv
 if getattr(RoboDojoEnv,'_mock_metrics_installed',False):return
 orig=RoboDojoEnv.chunk_step
 def timed(self,actions):
  fingerprints=None; batch_hash=None
  if os.environ.get('CLOSED_LOOP_POLICY')=='1':
   from action_provenance import action_fingerprints, batch_fingerprint
   fingerprints=action_fingerprints(actions)
   batch_hash=batch_fingerprint(actions)
  t=time.monotonic();result=orig(self,actions);dt=time.monotonic()-t
  _,_,terminated,truncated,infos=result;info=infos[-1];mask=info.get('executed_mask')
  record={'seed_offset':self.seed_offset,'time':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'pid':os.getpid(),'instance':id(self),'requested_lanes':int(actions.shape[0]),'horizon':int(actions.shape[1]),'executed':int(mask.sum().item()) if mask is not None else None,'terminated':int(terminated.any(dim=1).sum().item()),'truncated':int(truncated.any(dim=1).sum().item()),'seconds':dt}
  from episode_telemetry import lane_outcomes
  if not hasattr(self,'_matrix_episode_indices'):self._matrix_episode_indices=[0]*int(actions.shape[0])
  record['lanes']=lane_outcomes(terminated,truncated,info,self._matrix_episode_indices,require_complete=os.environ.get('MATRIX_REQUIRE_EPISODE_METRICS')=='1')
  if fingerprints is not None:record['actions']=fingerprints;record['action_batch_sha256']=batch_hash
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
