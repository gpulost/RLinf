"""Two decision-time critics sharing a head, startup head-only fitting and GAE."""
import os,json,time
from pathlib import Path
import torch
import torch.distributed as dist
from rlinf.algorithms.utils import safe_normalize

def temporal_targets(rewards,dones,pre,post,gamma,lam):
 # Text edge has zero reward, gamma=lambda=1. Only physical edges discount.
 T=rewards.shape[0];at=torch.zeros_like(rewards);aa=torch.zeros_like(rewards);next_adv=torch.zeros_like(rewards[0])
 for t in reversed(range(T)):
  alive=(~dones[t+1]).to(rewards.dtype)
  aa[t]=rewards[t]+gamma*alive*pre[t+1]-post[t]+gamma*lam*alive*next_adv
  at[t]=post[t]-pre[t]+aa[t]
  next_adv=at[t]
 return at,aa,at+pre[:-1],aa+post

def head_values(actor,features,batch=256):
 shape=features.shape[:-1];flat=features.reshape(-1,features.shape[-1]);outs=[]
 with torch.no_grad():
  for f in flat.split(batch):
   out=actor.model(forward_inputs={'critic_only_features':f.to(actor.device)},compute_values=True)
   outs.append(out['values'].float().cpu())
 return torch.cat(outs).reshape(*shape,1)

def report(actor, data):
 actor.logger.info("DM05 value warmup: %s", data)

def prepare(actor, batch, algorithm_cfg=None):
 b=batch
 algorithm_cfg = algorithm_cfg if algorithm_cfg is not None else actor.cfg.algorithm
 if actor.is_weight_offloaded:actor.load_param_and_grad(actor.device)
 if actor.is_optimizer_offloaded:actor.load_optimizer(actor.device)
 # Rollout transports prompt-only bootstrap features after scalar value in prev_values.
 transported=b['prev_values'];assert transported.shape[-1]>1,transported.shape
 pre_features=transported[...,1:].contiguous();post_features=b['forward_inputs']['action_value_features']
 rewards=b['rewards'].sum(-1,keepdim=True);dones=b['dones'].any(-1,keepdim=True)
 T=rewards.shape[0];assert pre_features.shape[0]==T+1 and post_features.shape[0]==T
 pre=head_values(actor,pre_features);post=head_values(actor,post_features)
 gamma=float(algorithm_cfg.gamma);lam=float(algorithm_cfg.gae_lambda)
 mask=b.get('loss_mask');mask=torch.ones_like(rewards,dtype=torch.bool) if mask is None else mask.any(-1,keepdim=True)
 if not getattr(actor,'_r6_warmed',False):
  from rlinf.algorithms.dm05_gradient_sync import validate_no_shard_orig_params
  validate_no_shard_orig_params(actor.model)
  # Lambda=1 targets expose observed terminal rewards; bootstrap only at rollout cuts.
  _,_,targets,_=temporal_targets(rewards,dones,pre,post,gamma,1.)
  feats=torch.cat((pre_features[:-1].reshape(-1,pre_features.shape[-1]),post_features.reshape(-1,post_features.shape[-1])),0)
  target=targets.reshape(-1,1).repeat(2,1);valid=mask.reshape(-1,1).repeat(2,1)
  per_rank=int(actor.cfg.actor.global_batch_size)//actor._world_size
  passes=int(os.environ.get('DM05_VALUE_WARMUP_PASSES','2'));losses=[]
  if per_rank < 1 or passes < 1: raise ValueError('DM05 critic warmup requires positive batch size and passes')
  # Equal warmup loop counts are required for its collective operations.
  lengths=torch.tensor([len(feats), -len(feats)],device=actor.device,dtype=torch.int64)
  dist.all_reduce(lengths,op=dist.ReduceOp.MAX)
  if lengths[0].item() != -lengths[1].item(): raise ValueError('DM05 critic warmup requires equal feature counts on all ranks')
  actor.model.train();applied=0
  for epoch in range(passes):
   order=torch.randperm(len(feats),generator=torch.Generator().manual_seed(42+epoch+actor._rank))
   for ids in order.split(per_rank):
    weights=valid[ids].to(actor.device);count=weights.sum().float();dist.all_reduce(count)
    # All ranks agree to skip an empty global minibatch, including AdamW decay.
    if count.item() == 0: continue
    actor.optimizer.zero_grad(set_to_none=True)
    with actor.model.no_sync():
     out=actor.model(forward_inputs={'critic_only_features':feats[ids].to(actor.device)},compute_values=True)['values']
     loss=(torch.nn.functional.huber_loss(out,target[ids].to(out),delta=1.,reduction='none')*weights).sum()*actor._world_size/count
     loss.backward()
    bad=[]
    for n,p in actor.model.named_parameters():
     if 'value_head' not in n and p.grad is not None:
      if bool(torch.count_nonzero(p.grad)):bad.append(n)
      p.grad=None
    if bad:raise AssertionError('Warmup produced nonzero policy gradients: '+str(bad[:3]))
    from rlinf.algorithms.dm05_gradient_sync import sync_gradients
    from rlinf.algorithms.dm05_gradient_sync import restore_idle_parameter_views
    restore_idle_parameter_views(actor.model)
    sync_gradients(actor.optimizer)
    # Head-only gradients; policy optimizer state is neither created nor stepped.
    params=[p for n,p in actor.model.named_parameters() if 'value_head' in n and p.grad is not None]
    norm=torch.nn.utils.clip_grad_norm_(params,1.)
    if not torch.isfinite(norm):raise FloatingPointError('Nonfinite critic warmup gradient')
    actor.optimizer.step();applied+=1;losses.append(float(loss.detach()))
   report(actor,dict(phase='head_only',pass_completed=epoch+1,passes=passes,updates=applied,mean_loss=sum(losses)/len(losses) if losses else None,policy_gradients_absent=True))
  actor.optimizer.zero_grad(set_to_none=True)
  if applied:
   actor._r6_warmed=True
   pre=head_values(actor,pre_features);post=head_values(actor,post_features)
   report(actor,dict(phase='complete',passes=passes,updates=applied,policy_gradients_absent=True,advantages_recomputed=True,first_loss=losses[0],last_loss=losses[-1]))
  else:
   report(actor,dict(phase='skipped_no_valid_samples',passes=passes,updates=0))
 at,aa,rt,ra=temporal_targets(rewards,dones,pre,post,gamma,lam)
 # Only scalar values enter native replay. Keep T+1 length for native schema.
 b['prev_values']=torch.cat((post,pre[-1:]),0)
 b['prev_text_values']=pre[:-1];b['text_returns']=rt
 normalize = algorithm_cfg.get('normalize_advantages', True) if hasattr(algorithm_cfg, 'get') else getattr(algorithm_cfg, 'normalize_advantages', True)
 if normalize is None: normalize = True
 b['text_advantages']=safe_normalize(at,mask) if normalize else at
 b['advantages']=safe_normalize(aa,mask) if normalize else aa
 b['returns']=ra
 actor.model.train()
 return {'r6/value_pre_mean':float(pre[:-1].mean()),'r6/value_post_mean':float(post.mean())}
