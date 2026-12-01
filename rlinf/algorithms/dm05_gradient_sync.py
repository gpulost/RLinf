"""One explicit, bounded NO_SHARD gradient reduction per optimizer update."""
import torch
import torch.distributed as dist

@torch.no_grad()
def sync_gradients(optimizer,max_elements=16*1024*1024):
 params=[p for group in optimizer.param_groups for p in group['params']]
 device=params[0].device
 flags=torch.tensor([p.grad is not None for p in params],device=device,dtype=torch.int32)
 dist.all_reduce(flags,op=dist.ReduceOp.SUM)
 active=flags.cpu().tolist();world=dist.get_world_size()
 bucket=[];size=0;dtype=None
 def flush():
  nonlocal bucket,size,dtype
  if not bucket:return
  flat=torch.cat([view for view in bucket]);dist.all_reduce(flat);flat.div_(world)
  offset=0
  for view in bucket:
   n=view.numel();view.copy_(flat[offset:offset+n]);offset+=n
  bucket=[];size=0;dtype=None
 for p,count in zip(params,active):
  if count==0:continue
  if p.grad is None:p.grad=torch.zeros_like(p)
  grad=p.grad
  if not grad.is_contiguous():raise ValueError('Expected contiguous optimizer gradient')
  for chunk in grad.view(-1).split(max_elements):
   if bucket and (size+chunk.numel()>max_elements or chunk.dtype!=dtype):flush()
   bucket.append(chunk);size+=chunk.numel();dtype=chunk.dtype
 flush()


def restore_idle_parameter_views(model):
    """Restore original FSDP parameter identities after head-only forward."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._flat_param import HandleTrainingState
    seen = set()
    for module in model.modules():
        if not isinstance(module, FSDP):
            continue
        handle = getattr(module, "_handle", None)
        if handle is None or id(handle) in seen:
            continue
        seen.add(id(handle))
        if handle.uses_sharded_strategy or not handle._use_orig_params:
            continue
        if handle._training_state != HandleTrainingState.IDLE:
            raise RuntimeError(f"Expected idle FSDP handle: {handle._training_state}")
        handle._use_unsharded_views(as_params=True)


def validate_no_shard_orig_params(model):
    """The manual warmup reduction requires full, original parameters per rank."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    for module in model.modules():
        if isinstance(module, FSDP):
            handle = getattr(module, "_handle", None)
            if handle is not None and (handle.uses_sharded_strategy or not handle._use_orig_params):
                raise ValueError("DM05 CoT head warmup requires FSDP NO_SHARD and use_orig_params=True")
