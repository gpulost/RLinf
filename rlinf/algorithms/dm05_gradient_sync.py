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


@torch.no_grad()
def restore_frozen_dm05_embedding_identity(model):
    """Restore only the known tied frozen embedding after a completed backward.

    NO_SHARD FSDP can leave a Tensor view registered after backward. On the
    next pre-forward, PyTorch 2.7 mistakes that view for a replacement original
    parameter and attempts a 1D writeback. Refuse any non-identical view: this
    must never discard a legitimate parameter update or alter accumulated grads.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp._flat_param import HandleTrainingState

    def fail(reason):
        raise RuntimeError(f"Cannot restore frozen DM05 embedding: {reason}")

    if not isinstance(model, FSDP):
        fail("expected root FSDP")
    try:
        vlm = model.module.dm05.model.vlm
        embedding = vlm.model.language_model.embed_tokens
        head = vlm.lm_head
    except AttributeError as error:
        raise RuntimeError("Cannot restore frozen DM05 embedding: model path is missing") from error
    if not isinstance(embedding, FSDP):
        fail("embedding must have its own FSDP wrapper")
    handle = getattr(embedding, "_handle", None)
    if (handle is None or handle.uses_sharded_strategy or not handle._use_orig_params
            or handle._training_state != HandleTrainingState.IDLE):
        fail("expected idle NO_SHARD handle with original parameters")
    flat = handle.flat_param
    infos = getattr(flat, "_param_infos", ())
    originals = getattr(flat, "_params", ())
    if (len(infos) != 1 or len(originals) != 1 or infos[0].param_name != "weight"
            or infos[0].module is not embedding.module):
        fail("embedding handle must own only its weight")
    original = originals[0]
    current = getattr(infos[0].module, "weight", None)
    tied = getattr(head, "weight", None)
    if not isinstance(original, torch.nn.Parameter) or not all(
        isinstance(t, torch.Tensor) for t in (current, tied, flat)
    ):
        fail("missing original, current or tied weight")
    if original.ndim != 2 or not original.numel():
        fail("invalid embedding shape")
    for label, tensor in (("original", original), ("current", current), ("head", tied), ("flat", flat)):
        if tensor.requires_grad or tensor.grad is not None:
            fail(f"{label} weight must be frozen and have no gradient")
    if current is not original and isinstance(current, torch.nn.Parameter):
        fail("current weight is a different Parameter")
    # The head is outside this handle. Do not mutate the embedding and only
    # then discover that an unrelated head object could not be repaired.
    if tied is not original:
        fail("tied head is not the original Parameter")

    def same_view(a, b):
        return (a.device == b.device and a.dtype == b.dtype and a.shape == b.shape
                and a.stride() == b.stride() and a.storage_offset() == b.storage_offset()
                and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr())

    if not same_view(current, original) or not same_view(tied, original):
        fail("embedding or tied head is not the original storage view")
    if (flat.device != original.device or flat.dtype != original.dtype
            or flat.untyped_storage().data_ptr() != original.untyped_storage().data_ptr()):
        fail("embedding is not backed by the owned flat parameter")
    changed = current is not original
    if changed:
        handle._use_unsharded_views(as_params=True)
    if getattr(infos[0].module, "weight", None) is not original or getattr(head, "weight", None) is not original:
        fail("embedding and tied head identity were not restored")
    return changed
