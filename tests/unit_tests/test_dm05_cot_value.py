"""CPU contract checks for packed prompt values and two decision-time critics."""
import importlib, os, inspect
import contextlib
from types import SimpleNamespace
import pytest
import torch

T, B, H = 3, 2, 2560

class Model:
    def __init__(self): self.inputs=[]; self.training=False
    def __call__(self, *, forward_inputs, compute_values):
        assert compute_values
        x=forward_inputs['critic_only_features']
        assert x.shape[-1] == H
        self.inputs.append(x.detach().clone())
        return {'values': 1.0 + 0.1*x[:,0:1] + 0.2*x[:,1:2]}
    def train(self): self.training=True


def fixture_batch():
    # Packed first column is a deliberately wrong old scalar; features follow.
    features=torch.zeros((T+1,B,H))
    features[...,0]=torch.tensor([[1.,2.],[3.,4.],[5.,6.],[7.,8.]])
    features[...,1]=torch.tensor([[.5,.6],[.7,.8],[.9,1.],[1.1,1.2]])
    action=torch.zeros((T,B,H))
    action[...,0]=torch.tensor([[10.,20.],[30.,40.],[50.,60.]])
    action[...,1]=torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
    rewards=torch.tensor([[[1.,2.],[0.,4.]], [[1.,0.],[3.,-1.]], [[4.,1.],[2.,5.]]])
    dones=torch.zeros((T+1,B,2),dtype=torch.bool)
    dones[2,0,1]=True  # env 0 terminated at the second physical edge
    dones[3,1,0]=True  # env 1 terminated on final edge
    loss_mask=torch.tensor([[[1,1],[1,0]],[[1,1],[0,0]],[[1,0],[1,1]]],dtype=torch.bool)
    return {'prev_values':torch.cat((torch.full((T+1,B,1),-99.),features),-1),
            'forward_inputs':{'action_value_features':action},'rewards':rewards,'dones':dones,'loss_mask':loss_mask},features,action


def make_actor(batch):
    a=SimpleNamespace(model=Model(),device=torch.device('cpu'),is_weight_offloaded=False,is_optimizer_offloaded=False,
        _r6_warmed=True,_rank=0,_world_size=1,cfg=SimpleNamespace(algorithm=SimpleNamespace(gamma=.9,gae_lambda=.8)))
    a.rollout_batch=batch
    a.env_batches={'target':batch,'untouched':{'sentinel':torch.tensor([123.])}}
    return a


def independent_reference(batch,pre,post):
    r=batch['rewards'].sum(-1);done=batch['dones'].any(-1);mask=batch['loss_mask'].any(-1)
    at=torch.zeros((T,B));aa=torch.zeros((T,B));
    # Explicit scalar per-lane reference. The text edge has gamma=lambda=1.
    for b in range(B):
        future=0.
        for t in range(T-1,-1,-1):
            alive=0. if bool(done[t+1,b]) else 1.
            advantage=float(r[t,b])+.9*alive*float(pre[t+1,b])-float(post[t,b])+.9*.8*alive*future
            text=float(post[t,b])-float(pre[t,b])+advantage
            aa[t,b]=advantage;at[t,b]=text;future=text
    def normalize(x):
        selected=x[mask]; return (x-selected.mean())/(selected.std()+1e-5)
    return normalize(at).unsqueeze(-1),normalize(aa).unsqueeze(-1),(at+pre[:-1]).unsqueeze(-1),(aa+post).unsqueeze(-1)


def implementation():
    return importlib.import_module('rlinf.algorithms.dm05_cot_training').prepare


def test_packed_value_dual_critic_gae_masks_bootstrap_and_batch_identity():
    batch,features,action=fixture_batch();actor=make_actor(batch)
    pre=1.+.1*features[...,0]+.2*features[...,1]
    post=1.+.1*action[...,0]+.2*action[...,1]
    text_adv,action_adv,text_return,action_return=independent_reference(batch,pre,post)
    metrics=implementation()(actor,batch)
    assert actor.env_batches['target'] is batch
    assert actor.env_batches['untouched']['sentinel'].tolist()==[123.]
    assert len(actor.model.inputs)==2
    torch.testing.assert_close(actor.model.inputs[0],features.reshape(-1,H))
    torch.testing.assert_close(actor.model.inputs[1],action.reshape(-1,H))
    torch.testing.assert_close(batch['prev_values'],torch.cat((post,pre[-1:]),0).unsqueeze(-1))
    torch.testing.assert_close(batch['prev_text_values'],pre[:-1].unsqueeze(-1))
    torch.testing.assert_close(batch['text_advantages'],text_adv,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(batch['advantages'],action_adv,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(batch['text_returns'],text_return,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(batch['returns'],action_return,atol=2e-6,rtol=2e-6)
    assert batch['prev_values'].shape==(T+1,B,1)
    assert batch['forward_inputs']['action_value_features'] is action
    assert actor.model.training
    assert metrics['r6/value_pre_mean']==pytest.approx(float(pre[:-1].mean()))
    assert metrics['r6/value_post_mean']==pytest.approx(float(post.mean()))


def test_terminal_blocks_bootstrap_while_truncated_lane_bootstraps():
    batch,features,_=fixture_batch();a=make_actor(batch);implementation()(a,batch)
    baseline=batch['returns'].clone()
    changed,features,_=fixture_batch()
    changed['prev_values'][-1,:,1] += 100.0
    implementation()(make_actor(changed),changed)
    # The open final edge sees the altered bootstrap; the terminal one does not.
    assert not torch.equal(baseline[:,0],changed['returns'][:,0])
    torch.testing.assert_close(baseline[:,1],changed['returns'][:,1])


def test_entirely_masked_advantages_remain_finite():
    batch,_,_=fixture_batch()
    batch['loss_mask'].zero_()
    implementation()(make_actor(batch),batch)
    assert torch.isfinite(batch['advantages']).all()
    assert torch.isfinite(batch['text_advantages']).all()


def test_head_only_warmup_recomputes_critics_without_policy_update(monkeypatch):
    mod=importlib.import_module('rlinf.algorithms.dm05_cot_training')
    sync=importlib.import_module('rlinf.algorithms.dm05_gradient_sync')
    monkeypatch.setattr(mod.dist,'all_reduce',lambda x, **kwargs:None)
    monkeypatch.setattr(sync,'sync_gradients',lambda optimizer:None)
    monkeypatch.setattr(sync,'restore_idle_parameter_views',lambda model:None)
    monkeypatch.setenv('DM05_VALUE_WARMUP_PASSES','1')
    class TrainableModel(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.value_head=torch.nn.Linear(H,1); self.policy=torch.nn.Linear(2,2)
            torch.nn.init.zeros_(self.value_head.weight); torch.nn.init.zeros_(self.value_head.bias)
        def forward(self, *, forward_inputs, compute_values):
            return {'values':self.value_head(forward_inputs['critic_only_features'])}
        def no_sync(self):return contextlib.nullcontext()
    batch,features,action=fixture_batch(); actor=make_actor(batch);actor._r6_warmed=False
    actor.model=TrainableModel();actor.optimizer=torch.optim.Adam(actor.model.parameters(),lr=.01)
    actor.cfg.actor=SimpleNamespace(global_batch_size=4)
    actor.logger=SimpleNamespace(info=lambda *args:None)
    old_policy=[x.detach().clone() for x in actor.model.policy.parameters()]
    old_head=[x.detach().clone() for x in actor.model.value_head.parameters()]
    implementation()(actor,batch)
    assert actor._r6_warmed
    assert any(not torch.equal(a,b) for a,b in zip(old_head,actor.model.value_head.parameters()))
    assert all(torch.equal(a,b) for a,b in zip(old_policy,actor.model.policy.parameters()))
    assert all(p not in actor.optimizer.state for p in actor.model.policy.parameters())
    with torch.no_grad():
        pre=actor.model.value_head(features).squeeze(-1);post=actor.model.value_head(action).squeeze(-1)
    torch.testing.assert_close(batch['prev_values'],torch.cat((post,pre[-1:]),0).unsqueeze(-1))
    text_adv,action_adv,text_return,action_return=independent_reference(batch,pre,post)
    torch.testing.assert_close(batch['text_advantages'],text_adv,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(batch['advantages'],action_adv,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(batch['text_returns'],text_return,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(batch['returns'],action_return,atol=2e-6,rtol=2e-6)


def test_prepared_batch_flows_through_real_actor_merge():
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    batch,_,_=fixture_batch();actor=make_actor(batch)
    batch['prev_logprobs']=torch.zeros(T,B,1)
    batch['loss_mask_sum']=torch.full((T,B,1),float(T))
    implementation()(actor,batch)
    expected={k:batch[k].clone() for k in ('prev_values','prev_text_values','advantages','text_advantages','returns','text_returns')}
    class Alg(dict):
        reward_type='chunk_level'
        loss_type='actor_critic'
    spec=SimpleNamespace(name='target')
    layout=SimpleNamespace(specs=[spec],reference_lengths=lambda weighting:{'target':float(T)})
    actor._rollout_geometry=SimpleNamespace(layout=layout)
    actor.env_batches={'target':batch}
    actor._env_algorithm_cfgs={'target':Alg()}
    actor.cfg.algorithm={'env_weighting':'trajectory'}
    actor._model_env_name=lambda name:None
    pools=EmbodiedFSDPActor._merge_env_batches(actor)
    assert actor.env_batches=={}
    assert len(pools)==1
    pool=pools[0]
    for name,value in expected.items():
        trimmed=value[:-1] if name=='prev_values' else value
        torch.testing.assert_close(pool[name],trimmed.reshape(T*B,1))
    torch.testing.assert_close(pool['forward_inputs']['action_value_features'],batch['forward_inputs']['action_value_features'].reshape(T*B,H))


def test_cot_token_loss_matches_global_reference_across_unequal_microbatches():
    from dexbotic.rl.pi05.cot_ppo import cot_loss, valid_token_mask
    features=torch.tensor([[.2,.3,.4],[.1,.7,.5],[.9,.2,.1],[.4,.6,.8],[.3,.5,.7]])
    masks=torch.tensor([[1,0,1],[0,1,0],[1,1,1],[0,0,0],[1,0,0]],dtype=torch.bool)
    decisions=torch.tensor([[1],[1],[0],[1],[1]],dtype=torch.bool)
    adv=torch.tensor([[.5],[-.7],[1.2],[.3],[.8]])
    mask=valid_token_mask({'cot_policy_mask':masks}, decisions)
    total=int(mask.sum());assert total==4
    weight=torch.tensor(.3,requires_grad=True)
    new=features*weight
    ratio=new.exp();raw=-adv*ratio;clipped=-adv*ratio.clamp(.8,1.2)
    reference=torch.maximum(raw,clipped).masked_fill(~mask,0.).sum()/total
    expected=torch.autograd.grad(reference,weight)[0]
    grads=[]
    for slices in ((slice(0,1),slice(1,3)),(slice(3,5),)):
        local_rows=sum(features[sl].shape[0] for sl in slices)
        loss=0.
        for sl in slices:
            rows=features[sl].shape[0]
            part,_=cot_loss(features[sl]*weight, torch.zeros_like(features[sl]), mask[sl], adv[sl],
                clip_low=.2,clip_high=.2,denominator=total,scale=2*local_rows/rows)
            loss=loss+part/(local_rows/rows)
        grads.append(torch.autograd.grad(loss,weight)[0])
    torch.testing.assert_close(sum(grads)/2, expected)
    zero,_=cot_loss(features*weight,torch.zeros_like(features),torch.zeros_like(mask),adv,
        clip_low=.2,clip_high=.2,denominator=0,scale=2.)
    assert torch.isfinite(zero) and zero.item()==0
    assert torch.autograd.grad(zero,weight)[0].item()==0


def test_real_actor_advantage_dispatch_prepares_then_merges(monkeypatch):
    from rlinf.workers.actor import embodied_fsdp_actor_worker as worker
    batch,_,_=fixture_batch();actor=make_actor(batch)
    batch['prev_logprobs']=torch.zeros(T,B,1)
    batch['loss_mask_sum']=torch.full((T,B,1),float(T))
    class Alg(dict):
        reward_type='chunk_level';loss_type='actor_critic';adv_type='gae';gamma=.9;gae_lambda=.8
    spec=SimpleNamespace(name='target',scoped=lambda metrics:metrics)
    layout=SimpleNamespace(specs=[spec],reference_lengths=lambda weighting:{'target':float(T)})
    actor._rollout_geometry=SimpleNamespace(layout=layout)
    actor.env_batches={'target':batch};actor._env_algorithm_cfgs={'target':Alg()}
    actor.cfg.algorithm=Alg();actor.cfg.runner=SimpleNamespace(task_type='embodied')
    actor.cfg.actor=SimpleNamespace(model=SimpleNamespace(num_action_chunks=2))
    actor._uses_dm05_cot=lambda:True;actor._group_success_metrics={};actor._model_env_name=lambda name:None
    actor.worker_timer=lambda *args,**kwargs:contextlib.nullcontext()
    actor._merge_env_batches=lambda:worker.EmbodiedFSDPActor._merge_env_batches(actor)
    monkeypatch.setattr(worker,'compute_rollout_metric_stats',lambda batch:{})
    monkeypatch.setattr(worker,'format_rollout_metrics',lambda stats:{})
    monkeypatch.setattr(worker,'merge_rollout_metric_stats',lambda stats:{})
    monkeypatch.setattr(worker,'calculate_adv_and_returns',lambda **kwargs:pytest.fail('native GAE called on packed values'))
    result=inspect.unwrap(worker.EmbodiedFSDPActor.compute_advantages_and_returns)(actor)
    assert actor.env_batches=={} and len(actor.rollout_batches)==1
    assert actor.rollout_batches[0]['prev_values'].shape==(T*B,1)
    assert actor.rollout_batches[0]['text_advantages'].shape==(T*B,1)
    assert 'r6/value_pre_mean' in result and 'r6/value_post_mean' in result


def test_dm05_warmup_checkpoint_marker_roundtrip(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    monkeypatch.setattr(FSDPModelManager, 'save_checkpoint', lambda self, path, step: None)
    monkeypatch.setattr(FSDPModelManager, 'load_checkpoint', lambda self, path: None)
    actor=object.__new__(EmbodiedFSDPActor)
    actor.cfg=OmegaConf.create({'actor':{'model':{'model_type':'dm05_pi05','refresh8':{'cot_token_ppo':True}}}})
    actor._rank=0
    actor._r6_warmed=True
    actor.optimizer_steps=7
    actor.grad_scaler=SimpleNamespace(state_dict=lambda:{'scale': 8.},load_state_dict=lambda value: setattr(actor, 'loaded_scaler', value))
    actor.save_checkpoint(str(tmp_path),step=3)
    actor._r6_warmed=False
    actor.optimizer_steps=0
    actor.load_checkpoint(str(tmp_path))
    assert actor._r6_warmed and actor.optimizer_steps == 7 and actor.loaded_scaler == {'scale': 8.}
    (tmp_path/'dm05_cot_manager_rank0.json').unlink()
    with pytest.raises(RuntimeError,match='warmup marker'):
        actor.load_checkpoint(str(tmp_path))


def test_prepare_respects_disabled_advantage_normalization():
    from rlinf.algorithms.dm05_cot_training import temporal_targets
    batch,features,action=fixture_batch(); actor=make_actor(batch)
    pre=(1.+.1*features[...,0]+.2*features[...,1]).unsqueeze(-1)
    post=(1.+.1*action[...,0]+.2*action[...,1]).unsqueeze(-1)
    expected_text,expected_action,_,_=temporal_targets(batch['rewards'].sum(-1,keepdim=True),batch['dones'].any(-1,keepdim=True),pre,post,.9,.8)
    cfg=SimpleNamespace(gamma=.9,gae_lambda=.8,normalize_advantages=False)
    implementation()(actor,batch,cfg)
    torch.testing.assert_close(batch['text_advantages'],expected_text)
    torch.testing.assert_close(batch['advantages'],expected_action)


def test_dm05_actor_rejects_non_gae_algorithm():
    from rlinf.workers.actor import embodied_fsdp_actor_worker as worker
    batch,_,_=fixture_batch();actor=make_actor(batch)
    class Alg(dict):
        reward_type='chunk_level';loss_type='actor_critic';adv_type='grpo';gamma=.9;gae_lambda=.8
    spec=SimpleNamespace(name='target')
    actor._rollout_geometry=SimpleNamespace(layout=SimpleNamespace(specs=[spec]))
    actor.env_batches={'target':batch};actor._env_algorithm_cfgs={'target':Alg()}
    actor.cfg.algorithm=Alg();actor.cfg.runner=SimpleNamespace(task_type='embodied')
    actor.cfg.actor=SimpleNamespace(model=SimpleNamespace(num_action_chunks=2))
    actor._uses_dm05_cot=lambda:True
    actor.worker_timer=lambda *args,**kwargs:contextlib.nullcontext()
    with pytest.raises(ValueError,match='requires gae'):
        inspect.unwrap(worker.EmbodiedFSDPActor.compute_advantages_and_returns)(actor)


def test_empty_global_warmup_never_steps_adamw_or_marks_complete(monkeypatch):
    mod=importlib.import_module('rlinf.algorithms.dm05_cot_training')
    monkeypatch.setattr(mod.dist,'all_reduce',lambda x, **kwargs:None)
    monkeypatch.setenv('DM05_VALUE_WARMUP_PASSES','1')
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.value_head=torch.nn.Linear(H,1)
        def forward(self, *, forward_inputs, compute_values):
            return {'values':self.value_head(forward_inputs['critic_only_features'])}
        def no_sync(self): return contextlib.nullcontext()
    batch,_,_=fixture_batch(); batch['loss_mask'].zero_();actor=make_actor(batch)
    actor._r6_warmed=False;actor.model=Model()
    actor.optimizer=torch.optim.AdamW(actor.model.parameters(),lr=.1,weight_decay=.1)
    actor.cfg.actor=SimpleNamespace(global_batch_size=4)
    actor.logger=SimpleNamespace(info=lambda *args:None)
    before=[p.detach().clone() for p in actor.model.parameters()]
    implementation()(actor,batch)
    assert not actor._r6_warmed and not actor.optimizer.state
    assert all(torch.equal(a,b) for a,b in zip(before,actor.model.parameters()))


def test_manual_warmup_rejects_sharded_or_non_original_parameters(monkeypatch):
    import torch.distributed.fsdp as fsdp
    from rlinf.algorithms.dm05_gradient_sync import validate_no_shard_orig_params
    class FakeFSDP:
        def __init__(self, sharded, original):
            self._handle=SimpleNamespace(uses_sharded_strategy=sharded,_use_orig_params=original)
        def modules(self): return [self]
    monkeypatch.setattr(fsdp,'FullyShardedDataParallel',FakeFSDP)
    for sharded,original in [(True,True),(False,False)]:
        with pytest.raises(ValueError,match='NO_SHARD'):
            validate_no_shard_orig_params(FakeFSDP(sharded,original))
    validate_no_shard_orig_params(FakeFSDP(False,True))


def test_nonunit_loss_weight_rejected_before_head_warmup(monkeypatch):
    from rlinf.workers.actor import embodied_fsdp_actor_worker as worker
    from rlinf.algorithms import dm05_cot_training
    batch,_,_=fixture_batch();actor=make_actor(batch)
    batch['loss_mask_sum']=torch.full((T,B,1),float(T)*2)
    class Alg(dict):
        reward_type='chunk_level';loss_type='actor_critic';adv_type='gae';gamma=.9;gae_lambda=.8
    spec=SimpleNamespace(name='target')
    actor._rollout_geometry=SimpleNamespace(layout=SimpleNamespace(specs=[spec],reference_lengths=lambda weight:{'target':float(T)}))
    actor.env_batches={'target':batch};actor._env_algorithm_cfgs={'target':Alg()}
    actor.cfg.algorithm=Alg();actor.cfg.runner=SimpleNamespace(task_type='embodied')
    actor.cfg.actor=SimpleNamespace(model=SimpleNamespace(num_action_chunks=2))
    actor._uses_dm05_cot=lambda:True
    actor.worker_timer=lambda *args,**kwargs:contextlib.nullcontext()
    monkeypatch.setattr(dm05_cot_training,'prepare',lambda *args:pytest.fail('warmup reached'))
    with pytest.raises(ValueError,match='unit trajectory weights'):
        inspect.unwrap(worker.EmbodiedFSDPActor.compute_advantages_and_returns)(actor)
