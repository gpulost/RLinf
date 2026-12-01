"""Lossless content deduplication of synchronized NO_SHARD optimizer replicas."""
import gc,hashlib,json,os,time,ctypes
from pathlib import Path
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import get_model_state_dict,set_model_state_dict,StateDictOptions

def trim():
 gc.collect()
 try:ctypes.CDLL('libc.so.6').malloc_trim(0)
 except OSError:pass

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()

def fingerprint(obj):
 h=hashlib.sha256()
 def visit(x):
  if isinstance(x,torch.Tensor):
   h.update(str((str(x.dtype),tuple(x.shape))).encode());flat=x.detach().reshape(-1)
   for i in range(0,flat.numel(),1048576):h.update(flat[i:i+1048576].cpu().contiguous().view(torch.uint8).numpy().tobytes())
  elif isinstance(x,dict):
   for k in sorted(x,key=str):h.update(repr(k).encode());visit(x[k])
  elif isinstance(x,(tuple,list)):
   h.update(type(x).__name__.encode())
   for v in x:visit(v)
  else:h.update(repr(x).encode())
 visit(obj);return h.hexdigest()

class HashWriter:
 def __init__(self,f):self.f=f;self.h=hashlib.sha256()
 def write(self,b):n=self.f.write(b);self.h.update(memoryview(b)[:n]);return n
 def flush(self):self.f.flush()
 def tell(self):return self.f.tell()

def write_tensor_file(obj,p):
 temp=p.with_suffix(p.suffix+'.partial')
 with temp.open('wb') as f:
  w=HashWriter(f);torch.save(obj,w);w.flush();info=dict(file=p.name,bytes=w.tell(),sha256=w.h.hexdigest())
 temp.rename(p);return info

def check_file(root,info):
 p=root/info['file']
 if p.stat().st_size!=info['bytes'] or digest(p)!=info['sha256']:raise ValueError('Checkpoint checksum mismatch: '+str(p))
 return p

def validate(model):
 from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,ShardingStrategy
 mods=[m for m in model.modules() if isinstance(m,FSDP)]
 if not mods or any(m.sharding_strategy!=ShardingStrategy.NO_SHARD for m in mods):raise ValueError('requires FSDP1 NO_SHARD')
 from rlinf.algorithms.dm05_gradient_sync import validate_no_shard_orig_params
 validate_no_shard_orig_params(model)

def restore_idle_parameter_views(model):
 """Restore original Parameter identities after head-only/NO_SHARD forwards."""
 from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
 from torch.distributed.fsdp._flat_param import HandleTrainingState
 seen=set()
 for module in model.modules():
  if not isinstance(module,FSDP):continue
  handle=getattr(module,'_handle',None)
  if handle is None or id(handle) in seen:continue
  seen.add(id(handle))
  if handle.uses_sharded_strategy or not handle._use_orig_params:continue
  if handle._training_state != HandleTrainingState.IDLE:
   raise RuntimeError('Parameter export requires idle FSDP handle: '+str(handle._training_state))
  handle._use_unsharded_views(as_params=True)

def direct_state(model):
 # NO_SHARD parameters already contain full values. Avoid FSDP hooks which
 # re-hide root-owned parameters when nested handles were selectively called.
 validate(model);restore_idle_parameter_views(model)
 state={}
 def name(n):return n.replace('_fsdp_wrapped_module.','').replace('_checkpoint_wrapped_module.','')
 for prefix,module in model.named_modules():
  for key,value in module._parameters.items():
   if value is None or key=='_flat_param':continue
   n=name((prefix+'.' if prefix else '')+key)
   if n in state:raise ValueError('Duplicate export key '+n)
   state[n]=value.detach()
  for key,value in module._buffers.items():
   if value is None or key in module._non_persistent_buffers_set:continue
   n=name((prefix+'.' if prefix else '')+key)
   if n in state:raise ValueError('Duplicate export buffer '+n)
   state[n]=value.detach()
 return state

@torch.no_grad()
def restore_direct_state(model,state):
 current=direct_state(model)
 if set(current)!=set(state):raise ValueError('Model key mismatch: '+str(set(current)^set(state)))
 for n,dest in current.items():
  src=state[n]
  if src.shape!=dest.shape or src.dtype!=dest.dtype:raise ValueError('Model metadata mismatch: '+n)
  dest.copy_(src)

def collective_call(fn, stage):
 """Fail every rank together when rank-local checkpoint work fails."""
 value = None
 error = None
 try:
  value = fn()
 except Exception as exc:
  error = f"{type(exc).__name__}: {exc}"
 errors = [None] * dist.get_world_size()
 dist.all_gather_object(errors, error)
 if any(item is not None for item in errors):
  raise RuntimeError(f"Stream checkpoint {stage} failed across ranks: {errors}")
 return value


def save(model,optimizer,scheduler,path,step):
 from rlinf.utils.utils import get_rng_state
 rank=dist.get_rank();world=dist.get_world_size();root=Path(path)/'stream_v1'
 def initialize():
  validate(model);root.mkdir(parents=True,exist_ok=True)
  if (root/'COMPLETE.json').exists(): raise FileExistsError(root/'COMPLETE.json')
  return get_rng_state()
 start=time.monotonic();rng=collective_call(initialize,'initialize')
 state=collective_call(lambda:direct_state(model),'model state')
 model_hash=collective_call(lambda:fingerprint(state),'model fingerprint')
 hashes=[None]*world;dist.all_gather_object(hashes,model_hash)
 if len(set(hashes))!=1:
  detail=collective_call(lambda:{k:fingerprint(v) for k,v in state.items()},'divergence fingerprint')
  all_details=[None]*world;dist.all_gather_object(all_details,detail)
  keys=set().union(*(d.keys() for d in all_details))
  differences=sorted(k for k in keys if len({d.get(k) for d in all_details})>1)
  collective_call(lambda:(root/'divergence.json').write_text(json.dumps(dict(keys=differences,rank_fingerprints=all_details),indent=2)) if rank==0 else None,'divergence report')
  raise ValueError('NO_SHARD model replicas diverged: '+str(differences[:12]))
 model_receipt=collective_call(lambda:write_tensor_file(state,root/'model.pt') if rank==0 else None,'model write')
 del state;trim()
 shared=collective_call(lambda:dict(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()),'optimizer state')
 opt_hash=collective_call(lambda:fingerprint(shared),'optimizer fingerprint')
 hashes=[None]*world;dist.all_gather_object(hashes,opt_hash)
 owners=[hashes.index(h) for h in hashes]
 for writer in sorted(set(owners)):
  def write_optimizer():
   if rank==writer:
    receipt=write_tensor_file(shared,root/f'optimizer_{rank}.pt')
    (root/f'optimizer_{rank}.json').write_text(json.dumps(receipt))
  collective_call(write_optimizer,f'optimizer write {writer}')
 del shared;trim()
 def write_rank():
  receipt=write_tensor_file(dict(rng=rng,rank=rank,world_size=world,step=step),root/f'rank_state_{rank}.pt')
  (root/f'rank_{rank}.json').write_text(json.dumps(receipt))
 collective_call(write_rank,'rank state write')
 def write_manifest():
  if rank==0:
   result=dict(model=model_receipt,format='dm05_no_shard_deduplicated_v2',world_size=world,step=step,
    optimizer_fingerprints=hashes,optimizer_owners=owners,
    optimizers={str(i):json.loads((root/f'optimizer_{i}.json').read_text()) for i in sorted(set(owners))},
    training=[json.loads((root/f'rank_{i}.json').read_text()) for i in range(world)],seconds=time.monotonic()-start)
   temp=root/'COMPLETE.pending';temp.write_text(json.dumps(result,indent=2)+'\n');temp.rename(root/'COMPLETE.json')
 collective_call(write_manifest,'manifest write')
 trim();return time.monotonic()-start


def load(model,optimizer,scheduler,path):
 from rlinf.utils.utils import set_rng_state
 rank=dist.get_rank();world=dist.get_world_size();root=Path(path)/'stream_v1'
 def read_manifest():
  validate(model);manifest=json.loads((root/'COMPLETE.json').read_text())
  if manifest['world_size']!=world:raise ValueError('Resume requires same world size')
  return manifest
 m=collective_call(read_manifest,'manifest read')
 def verify_files():
  if rank==0:
   check_file(root,m['model'])
   for info in m['optimizers'].values():check_file(root,info)
 collective_call(verify_files,'checksum verification')
 def restore_model():
  state=torch.load(root/m['model']['file'],map_location='cpu',weights_only=False)
  restore_direct_state(model,state)
 collective_call(restore_model,'model restore');trim()
 # One reader per host limits memory usage while independent hosts progress.
 import socket
 hosts=[None]*world;dist.all_gather_object(hosts,socket.gethostname())
 local_ranks=[r for r,h in enumerate(hosts) if h==hosts[rank]]
 slot=local_ranks.index(rank);rounds=max(hosts.count(h) for h in set(hosts))
 for reader in range(rounds):
  def restore_optimizer():
   if reader==slot:
    info=m['optimizers'][str(m['optimizer_owners'][rank])]
    payload=torch.load(root/info['file'],map_location='cpu',weights_only=False)
    optimizer.state.clear();torch.cuda.empty_cache()
    optimizer.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler'])
    for state in optimizer.state.values():
     for key,value in state.items():
      if isinstance(value,torch.Tensor) and value.device.type=='cpu':state[key]=value.clone()
  collective_call(restore_optimizer,f'optimizer restore {reader}');trim()
 def restore_rng():
  payload=torch.load(check_file(root,m['training'][rank]),map_location='cpu',weights_only=False)
  if payload['rank']!=rank or payload['step']!=m['step']:raise ValueError('Rank checkpoint metadata mismatch')
  set_rng_state(payload['rng'])
 collective_call(restore_rng,'rank RNG restore')
 return m['step']
