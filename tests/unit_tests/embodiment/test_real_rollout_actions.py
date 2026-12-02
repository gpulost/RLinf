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


def test_closed_loop_adapter_layout_override():
    from types import SimpleNamespace
    from matrix_contract import configure_state_action_order

    cfg = SimpleNamespace(env=SimpleNamespace(train=SimpleNamespace(state_action_order="native")))
    configure_state_action_order(cfg, None)
    assert cfg.env.train.state_action_order == "native"
    configure_state_action_order(cfg, "aloha")
    assert cfg.env.train.state_action_order == "aloha"
    configure_state_action_order(cfg, "native")
    assert cfg.env.train.state_action_order == "native"
    with pytest.raises(ValueError, match="MATRIX_STATE_ACTION_ORDER"):
        configure_state_action_order(cfg, "typo")


def test_aloha_layout_maps_native_bimanual_state_and_action():
    from rlinf.envs.sim.robodojo.robodojo_env import state_action_permutations

    to_policy, to_environment = state_action_permutations("aloha", [6, 6, 1, 1])
    physical_state = torch.tensor(list(range(12)) + [20, 21])
    expected_policy_state = torch.tensor(list(range(6)) + [20] + list(range(6, 12)) + [21])
    assert torch.equal(physical_state[to_policy], expected_policy_state)

    policy_action = torch.tensor(list(range(6)) + [20] + list(range(6, 12)) + [21])
    assert torch.equal(policy_action[to_environment], physical_state)
    assert state_action_permutations("native", [6, 6, 1, 1]) == (None, None)


def test_w1_gripper_mapping_uses_meters_and_preserves_input(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import rlinf.envs.sim.robodojo.robodojo_env as robodojo

    env = robodojo.RoboDojoEnv.__new__(robodojo.RoboDojoEnv)
    env.num_envs = 2
    env.center_crop = False
    env._state_perm, env._action_perm = robodojo.state_action_permutations("aloha", [6, 6, 1, 1])
    env.w1_gripper_width_m = 0.08
    env._elapsed_steps = torch.zeros(2, dtype=torch.long)
    env._session_ids = None
    env.ignore_terminations = False
    env.use_custom_reward = False
    env.record_metrics = False
    env.auto_reset = False
    env.cfg = SimpleNamespace(max_episode_steps=700)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    states = np.stack([np.arange(14, dtype=np.float32), np.arange(14, dtype=np.float32)])
    states[:, 12:] = [[0.0, 1.0], [0.5, 0.25]]
    raw_obs = [dict(state=state, full_image=image, instruction="test") for state in states]
    observed = env._extract_obs_image(raw_obs)["states"]
    torch.testing.assert_close(observed[:, [6, 13]], torch.tensor([[0.0, 0.08], [0.04, 0.02]]))
    torch.testing.assert_close(observed[:, 7:13], torch.from_numpy(states[:, 6:12]))

    received = []
    def remote(actions):
        received.append(actions.copy())
        return (raw_obs, [0.0, 0.0], [False, False], [False, False], [{}, {}])
    env._process = SimpleNamespace(step=SimpleNamespace(remote=remote))
    monkeypatch.setattr(robodojo.ray, "get", lambda value: value)
    actions = torch.arange(28, dtype=torch.float32).reshape(2, 1, 14)
    actions[:, :, 6] = torch.tensor([[0.0], [0.04]])
    actions[:, :, 13] = torch.tensor([[0.08], [0.10]])
    before = actions.clone()
    env.step(actions)
    torch.testing.assert_close(actions, before)
    np.testing.assert_allclose(received[0][:, :, [12, 13]], [[[0.0, 1.0]], [[0.5, 1.25]]])
    np.testing.assert_allclose(received[0][:, :, 6:12], before.numpy()[:, :, 7:13])
    env.w1_gripper_width_m = None
    original_observed = env._extract_obs_image(raw_obs)["states"]
    torch.testing.assert_close(original_observed[:, [6, 13]], torch.from_numpy(states[:, 12:]))
    env.step(actions)
    np.testing.assert_allclose(received[1][:, :, [12, 13]], before.numpy()[:, :, [6, 13]])


def test_w1_gripper_mapping_is_opt_in_and_requires_compatible_layout(monkeypatch):
    from omegaconf import OmegaConf
    from matrix_contract import configure_state_action_order, configure_w1_gripper_width
    from rlinf.envs.sim.robodojo.robodojo_env import RoboDojoEnv

    monkeypatch.setattr(RoboDojoEnv, "_init_env", lambda self: None)
    cfg = OmegaConf.create({"seed": 0, "group_size": 1, "auto_reset": False,
        "ignore_terminations": False, "use_rel_reward": False, "use_custom_reward": False,
        "use_fixed_reset_state_ids": False, "state_action_order": "native",
        "task_config": {"task_name": "test", "random": True, "action_dims": [6, 6, 1, 1]}})
    original = RoboDojoEnv(cfg, 1, 0, 1, None)
    assert original.w1_gripper_width_m is None
    wrapped = OmegaConf.create({"env": {"train": cfg}})
    configure_w1_gripper_width(wrapped, "0.08")
    with pytest.raises(ValueError, match="requires aloha order"):
        RoboDojoEnv(wrapped.env.train, 1, 0, 1, None)
    configure_state_action_order(wrapped, "aloha")
    configured = RoboDojoEnv(wrapped.env.train, 1, 0, 1, None)
    assert configured.w1_gripper_width_m == 0.08
    for value in ("nan", "inf", "0", "-1"):
        configure_w1_gripper_width(wrapped, value)
        with pytest.raises(ValueError, match="finite and positive"):
            RoboDojoEnv(wrapped.env.train, 1, 0, 1, None)


def test_episode_telemetry_uses_terminal_final_info_before_autoreset():
    from episode_telemetry import lane_outcomes

    # Simulate two completed lanes and one continuing lane. The outer episode
    # values deliberately represent reset state and must never win over final_info.
    term = torch.tensor([[False, True], [False, False], [False, False]])
    trunc = torch.tensor([[False, False], [False, True], [False, False]])
    info = {
        "_final_info": torch.tensor([True, True, False]),
        "episode": {"return": torch.zeros(3)},
        "final_info": {
            "success": torch.tensor([True, False, False]),
            "episode": {"success_once": torch.tensor([True, False, True]),
                        "return": torch.tensor([3.0, -2.0, 0.5]),
                        "episode_len": torch.tensor([94, 700, 100])},
        },
    }
    indices = [7, 4, 2]
    rows = lane_outcomes(term, trunc, info, indices, require_complete=True)
    assert rows == [
        {"lane": 0, "episode_index": 7, "terminated": True, "truncated": False,
         "success": True, "success_once": True, "return": 3.0, "episode_len": 94},
        {"lane": 1, "episode_index": 4, "terminated": False, "truncated": True,
         "success": False, "success_once": False, "return": -2.0, "episode_len": 700},
        {"lane": 2, "episode_index": 2, "terminated": False, "truncated": False,
         "success": False, "success_once": True, "return": 0.5, "episode_len": 100},
    ]
    assert indices == [8, 5, 2]
    info["_final_info"] = torch.tensor([False, True, False])
    with pytest.raises(ValueError, match="final_info mask"):
        lane_outcomes(term, trunc, info, indices)


def test_episode_telemetry_preserves_unknown_metrics_and_can_require_them():
    from episode_telemetry import lane_outcomes

    term = torch.tensor([[False]])
    trunc = torch.tensor([[True]])
    row = lane_outcomes(term, trunc, {}, [0])[0]
    assert row["success_once"] is None and row["return"] is None
    with pytest.raises(ValueError, match="missing required metrics"):
        lane_outcomes(term, trunc, {}, [0], require_complete=True)
