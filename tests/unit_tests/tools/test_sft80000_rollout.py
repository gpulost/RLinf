"""CPU checks of the SFT policy boundary and no-PPO rollout settings."""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3] / "examples/embodiment/tools/robodojo_matrix_adapter"
sys.path.insert(0, str(ROOT))
from sft80000_ext import build_policy, convert_observation
from sft80000_config import configure


def observation():
    return {"main_images": torch.full((2, 2, 3, 3), 10, dtype=torch.uint8),
            "wrist_images": torch.stack([torch.full((2, 2, 3, 3), 20, dtype=torch.uint8),
                                          torch.full((2, 2, 3, 3), 30, dtype=torch.uint8)], dim=1),
            "states": torch.arange(28, dtype=torch.float32).reshape(2, 14),
            "task_descriptions": ["a", "b"]}


def test_native_contract_and_validation():
    obs = observation()
    images, states, instructions = convert_observation(obs)
    assert [int(view[0, 0, 0, 0]) for view in images] == [10, 20, 30]
    np.testing.assert_array_equal(states, obs["states"].numpy())
    assert instructions == ["a", "b"]
    obs["wrist_images"] = obs["wrist_images"][:, :1]
    with pytest.raises(ValueError):
        convert_observation(obs)


def test_real_policy_boundary_preserves_actions_and_graph_setting(monkeypatch, tmp_path):
    import sft80000_ext
    monkeypatch.setattr(sft80000_ext, "_source", lambda: tmp_path)
    monkeypatch.setenv("SFT80000_MODEL_SHA", "fixed")
    monkeypatch.setenv("SFT80000_VELOCITY_GRAPH", "1")
    monkeypatch.setenv("SFT80000_BATCH_SIZE", "2")
    batch_calls = []
    batch_module = ModuleType("dexbotic.exp.dm05_qwen35_batch")
    def predict_batch(engine, requests):
        batch_calls.append(len(requests))
        return [np.broadcast_to(request["state"], (50, 14)).copy() for request in requests]
    batch_module.predict_batch = predict_batch
    monkeypatch.setitem(sys.modules, "dexbotic", ModuleType("dexbotic"))
    monkeypatch.setitem(sys.modules, "dexbotic.exp", ModuleType("dexbotic.exp"))
    monkeypatch.setitem(sys.modules, "dexbotic.exp.dm05_qwen35_batch", batch_module)
    monkeypatch.setenv("MOCK_OUTPUT", str(tmp_path))
    wrapper = tmp_path / "policy.py"
    wrapper.write_text('''import numpy as np\nimport torch\n_SOURCE = None\n_NATIVE_TO_POLICY = np.array([0,1,2,3,4,5,12,6,7,8,9,10,11,13])\n_POLICY_TO_NATIVE = np.argsort(_NATIVE_TO_POLICY)\nclass Model(torch.nn.Module):\n def __init__(self):\n  super().__init__(); self.p=torch.nn.Parameter(torch.ones(1)); self.configured=False\n def configure_inference_velocity_graph(self, enabled, stage_prefix_once):\n  self.configured=enabled and stage_prefix_once\n def inference_velocity_graph_stats(self): return {"replays": 1}\nclass Policy80000:\n def __init__(self, checkpoint_path, device):\n  self.engine=type("Engine",(),{"model": Model(),"prepare_input":lambda self, instruction, cameras, state, robot_type: {"state":state}})()\n def metadata(self):\n  return {"source_commit":"fixed","source_dirty":False,"action_kind":"absolute","chunk_size":50,"state_input":"simulator_native","action_output":"simulator_native","camera_order":["head","left_wrist","right_wrist"],"gripper_scale":"0_to_1"}\n def predict(self, images, states, instructions):\n  assert [x[0,0,0,0] for x in images]==[10,20,30]\n  return np.broadcast_to(states[:,None,:],(2,50,14)).copy()\n''')
    monkeypatch.setenv("SFT80000_WRAPPER", str(wrapper))
    monkeypatch.setenv("SFT80000_WRAPPER_SHA256", hashlib.sha256(wrapper.read_bytes()).hexdigest())
    policy = build_policy(SimpleNamespace(model_path=str(tmp_path)))
    actions, metadata = policy.predict_action_batch(observation())
    np.testing.assert_array_equal(actions[:, 0, :].numpy(), observation()["states"].numpy())
    assert torch.equal(metadata["forward_inputs"]["action"], actions)
    assert "prev_values" not in metadata and "prev_logprobs" not in metadata
    assert policy.model.configured
    assert batch_calls == [2]
    assert len(list(tmp_path.glob("sft-policy-*.jsonl"))) == 1


def test_config_uses_native_and_does_not_collect_ppo_data(tmp_path):
    cfg = OmegaConf.create({"actor":{"model":{"refresh8":{}}},
       "rollout":{"model":{"refresh8":{}},"pipeline_stage_num":1},
       "runner":{"logger":{}}, "env": {"train": {"task_config":{"max_episode_steps":700},
       "max_episode_steps":700, "video_cfg":{}, "w1_gripper_width_m":0.08},
       "eval":{"video_cfg":{}}}})
    out = configure(cfg, "/tmp/ckpt", tmp_path, "/tmp/assets")
    assert out.env.train.state_action_order == "native"
    assert "w1_gripper_width_m" not in out.env.train
    assert out.env.train.total_num_envs == 256
    assert out.env.train.task_config.shared_world_lanes_per_world == 16
    assert out.env.train.max_steps_per_rollout_epoch == 2400
    assert out.actor.model.num_action_chunks == 50
    assert out.rollout.pipeline_stage_num == 1
    assert out.rollout.collect_prev_infos is False
    assert out.rollout.collect_final_values is False
    assert out.rollout.enable_offload is False
    eight = configure(out, "/tmp/ckpt", tmp_path, "/tmp/assets", lanes_per_world=8, reset_concurrency=1)
    assert eight.env.train.task_config.shared_world_reset_concurrency == 1
    assert eight.env.train.total_num_envs == 128
    assert eight.env.train.task_config.shared_world_lanes_per_world == 8
    out.cluster = {"component_placement": {"actor": "0-7", "env,rollout": "0-7"}}
    smoke = configure(out, "/tmp/ckpt", tmp_path, "/tmp/assets", smoke=True)
    assert smoke.env.train.total_num_envs == 2
    assert smoke.env.train.task_config.shared_world_lanes_per_world == 2
    assert smoke.env.train.max_steps_per_rollout_epoch == 100
    assert smoke.cluster.component_placement.actor == "0"
    assert smoke.cluster.component_placement["env,rollout"] == "0"
