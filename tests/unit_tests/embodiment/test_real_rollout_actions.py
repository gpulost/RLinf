import importlib.util
from pathlib import Path
import sys

import pytest
import torch

ADAPTER = Path(__file__).resolve().parents[3] / 'examples/embodiment/tools/robodojo_matrix_adapter'
sys.path.insert(0, str(ADAPTER))
from action_provenance import action_fingerprints, batch_fingerprint, verify_action_transport

spec = importlib.util.spec_from_file_location('rollout_test_mock_ext', ADAPTER / 'mock_ext.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_policy_action_return_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setenv('PAIR_ARM', 'graph')
    monkeypatch.setenv('CLOSED_LOOP_POLICY', '1')
    monkeypatch.setenv('MOCK_OUTPUT', str(tmp_path))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    actions = torch.rand(2, 50, 14)
    value = torch.rand(2, 2561)
    expected = (actions, {'prev_values': value})
    class Model:
        def native_decode_graph_stats(self): return {'replays': 1}
    class Policy:
        dm05 = Model()
    got = module._run_and_discard(Policy(), 'action', {'states': torch.zeros(2, 14)}, lambda **kwargs: expected, {})
    assert got is expected and got[0] is actions
    got_value = module._run_and_discard(Policy(), 'value', {'states': torch.zeros(2, 14)}, lambda **kwargs: value, {})
    assert got_value is value


def test_provenance_handles_bootstrap_and_rejects_missing_or_zero():
    a = torch.rand(2, 50, 14)
    b = torch.rand(1, 50, 14)
    records = [{'method': 'action', 'actions': action_fingerprints(a), 'action_batch_sha256':batch_fingerprint(a)}, {'method': 'action', 'actions': action_fingerprints(b), 'action_batch_sha256':batch_fingerprint(b)}]
    proof = verify_action_transport(records, [{'actions': action_fingerprints(a), 'action_batch_sha256':batch_fingerprint(a)}], expected_lanes=2, expected_batches=1)
    assert proof['environment_action_rows'] == 2 and proof['policy_action_rows_including_bootstrap'] == 3
    with pytest.raises(ValueError, match='without matching'):
        verify_action_transport(records[:1], [{'actions': action_fingerprints(b), 'action_batch_sha256':batch_fingerprint(b)}], expected_lanes=1, expected_batches=1)
    zeros = action_fingerprints(torch.zeros(1, 50, 14))
    with pytest.raises(ValueError, match='all executed'):
        verify_action_transport([{'method':'action','actions':zeros,'action_batch_sha256':'z'}], [{'actions':zeros,'action_batch_sha256':'z'}], expected_lanes=1, expected_batches=1)


def test_lane_split_and_dtype_conversion_are_allowed():
    a = torch.rand(4, 50, 14)
    # Conversion to float64 and back to float32 preserves float32 values.
    rows = [{'method': 'action', 'actions': action_fingerprints(a), 'action_batch_sha256': batch_fingerprint(a)}]
    env = [{'actions':action_fingerprints(a[:2].double()), 'action_batch_sha256':batch_fingerprint(a[:2].double())},
           {'actions':action_fingerprints(a[2:].numpy()), 'action_batch_sha256':batch_fingerprint(a[2:].numpy())}]
    result = verify_action_transport(rows, env, expected_lanes=4, expected_batches=2)
    assert result['environment_action_rows']==4 and result['optional_exact_batch_matches']==0


def test_bfloat16_actions_are_hashable_and_preserved():
    a = torch.rand(2, 50, 14).bfloat16()
    assert action_fingerprints(a) == action_fingerprints(a.float().numpy())
    assert batch_fingerprint(a) == batch_fingerprint(a.float())


def test_closed_loop_config_enables_sampled_graphs():
    from types import SimpleNamespace as N
    from matrix_contract import configure_closed_loop
    refresh=N(native_decode_cuda_graph=False,cot_token_ppo=True,text_sampling="sample")
    train=N(task_config=N(),max_steps_per_rollout_epoch=2400,rollout_epoch=1)
    cfg=N(env=N(train=train),actor=N(model=N(num_action_chunks=50)),rollout=N(model=N(refresh8=refresh)))
    configure_closed_loop(cfg)
    assert train.task_config.random and train.seeds_path is None and not train.use_fixed_reset_state_ids
    assert cfg.rollout.model.inference_optimizations == {"enabled":True,"native_decode_graph":True,"ae_velocity_graph":True,"ae_prefix_stage_once":True,"delimiter_ids_cache":True,"blocked_index_reuse":True}
    train.rollout_epoch=2
    with pytest.raises(ValueError,match="schedule"):configure_closed_loop(cfg)


def test_actual_omegaconf_struct_model_merge():
    from omegaconf import OmegaConf, open_dict
    from matrix_contract import configure_inference_pair, configure_closed_loop
    config = OmegaConf.create({"actor":{"model":{"num_action_chunks":50,"refresh8":{"native_decode_cuda_graph":False,"cot_token_ppo":True,"text_sampling":"sample"}}},
        "rollout":{"model":{"refresh8":{"native_decode_cuda_graph":False,"cot_token_ppo":True,"text_sampling":"sample"}}},
        "env":{"train":{"task_config":{},"max_steps_per_rollout_epoch":2400,"rollout_epoch":1}}})
    with open_dict(config):
        configure_inference_pair(config,"graph","unused")
        configure_closed_loop(config)
    OmegaConf.set_struct(config,True)
    merged = OmegaConf.merge(config.actor.model,config.rollout.model)
    assert merged.inference_optimizations.ae_velocity_graph is True
    assert merged.inference_optimizations.ae_prefix_stage_once is True
    assert config.actor.model.inference_optimizations.ae_velocity_graph is False
